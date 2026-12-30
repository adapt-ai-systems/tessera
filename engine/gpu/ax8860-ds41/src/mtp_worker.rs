//! On-chip DSpark MTP drafting, Markov head, and KV rollback.

#[cfg(feature = "ax8860")]
use super::doorbell::{
    DS41_HIDDEN, DS41_INNER_RAW, DS41_KV_DIM, DS41_Q_RANK_RAW, DS41_VOCAB_CHUNK, DS41_VOCAB_CHUNKS,
    DS41_VOCAB_TP4_RAW,
};
#[cfg(feature = "ax8860")]
use super::fast_cpu::{
    ATTN_HEADS_TP4, ATTN_WIN_PAD, DynCmm, HC_EYE_4X4, KvCmmSlot, OFF_HC_COMB, OFF_HC_POST,
    OFF_HC_PRE, OFF_HC_RAW, OFF_HC_SQ, OFF_HC_XSQ, OFF_PLAIN_COS, OFF_PLAIN_SINF, OFF_PLAIN_SINI,
    StaticCmm, at_scratch_offs, quant_fp8_row, read_hc_mixes_par, upload_sinks_rows,
    write_attn_meta, write_hc_ctrl_buf,
};
#[cfg(feature = "ax8860")]
use super::mtp::{build_split_expert_plan, tp4_expert_slice_range};
#[cfg(feature = "ax8860")]
use super::ops::{RopeTable, apply_rope_interleaved, quant_fp8_e8m0, rms_norm_f32};
#[cfg(feature = "ax8860")]
use super::turbo_doorbell::TurboDoorbell;
#[cfg(feature = "ax8860")]
use super::turbo_proto::{CpuLayer, PhyMtpManifest, PhyProj, SlotStepReq, host_all_reduce_bf16};
#[cfg(feature = "ax8860")]
use super::weights::{Ds41Config, KvCaches, KvPoolSnap};
#[cfg(feature = "ax8860")]
use crate::axcl_rt::DeviceWorkerChannel;
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::doorbell::CmmBuf;
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::doorbell::Context;
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::gguf::bf16_to_f32;
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::math::{bf16_to_f32_slice, f32_to_bf16_slice};

#[cfg(feature = "ax8860")]
pub(crate) const MTP_B_EXEC: usize = 6;

#[cfg(feature = "ax8860")]
pub(crate) struct MtpWorkerState {
    pub(crate) mtp_cfg: Ds41Config,
    pub(crate) target_layer_ids: Vec<usize>,
    pub(crate) manifest: PhyMtpManifest,
    pub(crate) cpu_layers: Vec<CpuLayer>,
    pub(crate) main_norm: Vec<f32>,
    pub(crate) scmm: StaticCmm,
    pub(crate) sinks_b6: CmmBuf,
    pub(crate) mtp_win_kv: Vec<CmmBuf>,
    pub(crate) mtp_draft_kv: CmmBuf,
    pub(crate) slice_ranges: Vec<(usize, usize)>,
    pub(crate) main_hidden: Vec<Vec<f32>>,
    pub(crate) draft_logits: Vec<u16>,
    pub(crate) win_snap: Vec<Vec<u16>>,
    pub(crate) pool_snaps: Vec<KvPoolSnap>,
    pub(crate) snap_n_rows: usize,
}

#[cfg(feature = "ax8860")]
impl MtpWorkerState {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ctx: &Context,
        base_cfg: &Ds41Config,
        rank: usize,
        world: usize,
        max_batch: usize,
        manifest: PhyMtpManifest,
        cpu_layers: Vec<CpuLayer>,
        main_norm: Vec<f32>,
        final_norm: Vec<f32>,
    ) -> Result<Self, String> {
        let mut mtp_cfg = base_cfg.clone();
        mtp_cfg.n_layers = manifest.layers.len();
        mtp_cfg.n_routed_experts = base_cfg.dspark_n_routed_experts;
        mtp_cfg.n_activated_experts = base_cfg.dspark_n_activated_experts;
        mtp_cfg.compress_ratios = vec![0; mtp_cfg.n_layers];
        mtp_cfg.engram_layer_ids.clear();

        let scmm = StaticCmm::upload(ctx, &mtp_cfg, &cpu_layers, &final_norm)?;
        let sinks_b6 = upload_sinks_rows(ctx, &cpu_layers, MTP_B_EXEC)?;
        let mut mtp_win_kv = Vec::with_capacity(max_batch);
        for _ in 0..max_batch {
            let bytes = mtp_cfg.n_layers * ATTN_WIN_PAD * DS41_KV_DIM * 2;
            let mut buf = CmmBuf::alloc_cached(ctx, bytes)?;
            buf.as_mut_slice().fill(0);
            buf.flush_fast(bytes)?;
            mtp_win_kv.push(buf);
        }
        let d_bytes = ATTN_WIN_PAD * DS41_KV_DIM * 2;
        let mut mtp_draft_kv = CmmBuf::alloc_cached(ctx, d_bytes)?;
        mtp_draft_kv.as_mut_slice().fill(0);
        mtp_draft_kv.flush_fast(d_bytes)?;

        let slice_ranges: Vec<(usize, usize)> = (0..=mtp_cfg.n_routed_experts)
            .map(|e| tp4_expert_slice_range(e, rank, world, DS41_INNER_RAW))
            .collect();
        let n_tgt = base_cfg.dspark_target_layer_ids.len().max(1);
        let main_hidden = vec![vec![0.0f32; n_tgt * DS41_HIDDEN]; MTP_B_EXEC];
        let draft_logits = vec![0u16; base_cfg.dspark_block_size * DS41_VOCAB_TP4_RAW];
        let win_snap = vec![vec![0u16; MTP_B_EXEC * DS41_KV_DIM]; base_cfg.n_layers];
        let pool_snaps = vec![Vec::new(); MTP_B_EXEC];

        Ok(Self {
            mtp_cfg,
            target_layer_ids: base_cfg.dspark_target_layer_ids.clone(),
            manifest,
            cpu_layers,
            main_norm,
            scmm,
            sinks_b6,
            mtp_win_kv,
            mtp_draft_kv,
            slice_ranges,
            main_hidden,
            draft_logits,
            win_snap,
            pool_snaps,
            snap_n_rows: 0,
        })
    }

    pub(crate) fn reset_slot(&mut self, sid: usize) -> Result<(), String> {
        if let Some(buf) = self.mtp_win_kv.get_mut(sid) {
            let bytes = buf.size;
            buf.as_mut_slice().fill(0);
            buf.flush_fast(bytes)?;
        }
        Ok(())
    }

    /// Captures `h.mean(dim=2)` entering `target_layer_ids` (`[37, 38, 39]`) from CMM `hyper`.
    pub(crate) fn capture_target_hidden(
        &mut self,
        layer: usize,
        hyper: &mut CmmBuf,
        n_rows: usize,
    ) -> Result<(), String> {
        let Some(t_idx) = self.target_layer_ids.iter().position(|&id| id == layer) else {
            return Ok(());
        };
        let dim = DS41_HIDDEN;
        let hc = 4usize;
        hyper.inval_fast(n_rows * hc * dim * 4)?;
        let h_all =
            unsafe { std::slice::from_raw_parts(hyper.vir as *const f32, n_rows * hc * dim) };
        let off_dst = t_idx * dim;
        for b in 0..n_rows.min(self.main_hidden.len()) {
            let dst = &mut self.main_hidden[b][off_dst..off_dst + dim];
            let base = b * hc * dim;
            for d in 0..dim {
                dst[d] = 0.25
                    * (h_all[base + d]
                        + h_all[base + dim + d]
                        + h_all[base + 2 * dim + d]
                        + h_all[base + 3 * dim + d]);
            }
        }
        Ok(())
    }

    /// Snapshots target `win_kv` rows overwritten during verify.
    pub(crate) fn snapshot_target_win_kv(
        &mut self,
        kv_slot: &mut KvCmmSlot,
        n_layers: usize,
        window_size: usize,
        start_pos: usize,
        n_rows: usize,
    ) -> Result<(), String> {
        let hd = DS41_KV_DIM;
        let total_u16 = n_layers * ATTN_WIN_PAD * hd;
        let win = kv_slot.win_kv.as_u16_mut(total_u16);
        self.snap_n_rows = n_rows;
        for l in 0..n_layers {
            for k in 0..n_rows {
                let wslot = (start_pos + k) % window_size;
                let off = (l * ATTN_WIN_PAD + wslot) * hd;
                self.win_snap[l][k * hd..(k + 1) * hd].copy_from_slice(&win[off..off + hd]);
            }
        }
        Ok(())
    }

    /// Restores overwritten target `win_kv` rows for rejected draft positions `n_accepted+1..snap_n_rows`.
    pub(crate) fn rollback_target_kv(
        &mut self,
        kv_slot: &mut KvCmmSlot,
        cpu_slot: &mut KvCaches,
        n_layers: usize,
        window_size: usize,
        start_pos: usize,
        n_accepted: usize,
    ) -> Result<(), String> {
        let hd = DS41_KV_DIM;
        let total_u16 = n_layers * ATTN_WIN_PAD * hd;
        if n_accepted < self.pool_snaps.len() && !self.pool_snaps[n_accepted].is_empty() {
            cpu_slot.restore_pools(&self.pool_snaps[n_accepted]);
        }
        // Restore rejected positions in reverse wrap order.
        for k in (n_accepted + 1..self.snap_n_rows).rev() {
            let wslot = (start_pos + k) % window_size;
            for l in 0..n_layers {
                let off = (l * ATTN_WIN_PAD + wslot) * hd;
                {
                    let win = kv_slot.win_kv.as_u16_mut(total_u16);
                    win[off..off + hd].copy_from_slice(&self.win_snap[l][k * hd..(k + 1) * hd]);
                }
                kv_slot.win_kv.flush_slice_fast(off * 2, hd * 2)?;
            }
        }
        Ok(())
    }

    /// Projects `main_hidden[row_idx]` (`[15360]`) -> `main_x` (`[5120]`) and seeds `mtp_win_kv[slot][0..3, pos % win]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn seed_mtp_kv_row(
        &mut self,
        db: &mut TurboDoorbell,
        b: &mut DynCmm,
        plain_rope: &RopeTable,
        slot_id: usize,
        pos: usize,
        row_idx: usize,
    ) -> Result<(), String> {
        let dim = DS41_HIDDEN;
        let hd = DS41_KV_DIM;
        let rd = self.mtp_cfg.rope_head_dim;
        let eps = self.mtp_cfg.norm_eps;
        let mut acc = vec![0.0f32; dim];
        for k in 0..3usize {
            let src = &self.main_hidden[row_idx][k * dim..(k + 1) * dim];
            f32_to_bf16_slice(src, &mut b.hid.as_u16_mut(dim)[..dim]);
            b.hid.flush_fast(dim * 2)?;
            db.exec_mxfp8(
                &mut b.tbl,
                7,
                b.hid.phy,
                self.manifest.main_proj[k],
                b.out_hid.phy,
            )?;
            b.out_hid.inval_fast(dim * 2)?;
            let out = b.out_hid.as_u16_mut(dim);
            for (d, &u) in out.iter().enumerate() {
                acc[d] += bf16_to_f32(u);
            }
        }
        let mut main_x = vec![0.0f32; dim];
        rms_norm_f32(&acc, &self.main_norm, eps, &mut main_x);
        f32_to_bf16_slice(&main_x, &mut b.hid.as_u16_mut(dim)[..dim]);
        b.hid.flush_fast(dim * 2)?;

        let (rcos, rsin) = plain_rope.slice(pos);
        let wslot = pos % self.mtp_cfg.window_size;
        let n_mtp = self.mtp_cfg.n_layers;
        let mut kv_raw_f = vec![0.0f32; hd];
        let mut kv_norm_f = vec![0.0f32; hd];
        for m in 0..n_mtp {
            db.exec_mxfp8(
                &mut b.tbl,
                2,
                b.hid.phy,
                self.manifest.layers[m].wkv,
                b.kv.phy,
            )?;
            b.kv.inval_fast(hd * 2)?;
            bf16_to_f32_slice(b.kv.as_u16_mut(hd), &mut kv_raw_f);
            rms_norm_f32(&kv_raw_f, &self.cpu_layers[m].kv_norm, eps, &mut kv_norm_f);
            apply_rope_interleaved(&mut kv_norm_f[hd - rd..hd], rcos, rsin, false);
            quant_fp8_e8m0(&mut kv_norm_f, 32);
            let off = (m * ATTN_WIN_PAD + wslot) * hd;
            {
                let dst = &mut self.mtp_win_kv[slot_id].as_u16_mut(n_mtp * ATTN_WIN_PAD * hd)
                    [off..off + hd];
                f32_to_bf16_slice(&kv_norm_f, dst);
            }
            self.mtp_win_kv[slot_id].flush_slice_fast(off * 2, hd * 2)?;
        }
        Ok(())
    }

    /// Commits accepted verify tokens and rolls back rejected KV.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_verify(
        &mut self,
        db: &mut TurboDoorbell,
        b: &mut DynCmm,
        plain_rope: &RopeTable,
        kv_slot: &mut KvCmmSlot,
        cpu_slot: &mut KvCaches,
        n_target_layers: usize,
        window_size: usize,
        slot_id: usize,
        start_pos: usize,
        n_accepted: usize,
    ) -> Result<(), String> {
        self.rollback_target_kv(
            kv_slot,
            cpu_slot,
            n_target_layers,
            window_size,
            start_pos,
            n_accepted,
        )?;
        for k in 0..=n_accepted {
            self.seed_mtp_kv_row(db, b, plain_rope, slot_id, start_pos + k, k)?;
        }
        Ok(())
    }

    fn norm_phy(&self, idx: usize) -> u64 {
        self.scmm.norms.phy + (idx * DS41_HIDDEN * 4) as u64
    }

    fn hyper_addrs(&self, b: &DynCmm, proj_w: u64, norm_idx: usize) -> [u64; 12] {
        [
            b.out_hid.phy,
            b.hc_ctrl.phy + OFF_HC_POST as u64,
            b.hc_ctrl.phy + OFF_HC_COMB as u64,
            b.hc_ctrl.phy + OFF_HC_PRE as u64,
            proj_w,
            self.norm_phy(norm_idx),
            b.hid.phy,
            b.hc_mixes.phy,
            b.hyper.phy,
            b.hc_scratch.phy + OFF_HC_RAW as u64,
            b.hc_scratch.phy + OFF_HC_SQ as u64,
            b.hc_scratch.phy + OFF_HC_XSQ as u64,
        ]
    }

    fn attn_in_addrs(&self, b: &DynCmm, m: usize) -> [u64; 17] {
        let pw = &self.manifest.layers[m];
        [
            b.hid.phy,
            pw.wq_a.w,
            pw.wq_a.s,
            pw.wkv.w,
            pw.wkv.s,
            self.scmm.qnorms.phy + (m * DS41_Q_RANK_RAW * 4) as u64,
            self.scmm.kvnorms.phy + (m * DS41_KV_DIM * 4) as u64,
            pw.wq_b.w,
            pw.wq_b.s,
            b.rope_ctrl.phy + OFF_PLAIN_COS as u64,
            b.rope_ctrl.phy + OFF_PLAIN_SINF as u64,
            self.scmm.rope_swap.phy,
            b.q.phy,
            b.kv.phy,
            b.qrank.phy,
            b.qmid.phy,
            b.kvmid.phy,
        ]
    }

    fn attn_rows_addrs(&self, b: &DynCmm, slot_id: usize, m: usize) -> [u64; 11] {
        let (off_p, off_top, off_tot) = at_scratch_offs(MTP_B_EXEC);
        [
            b.q.phy,
            self.mtp_win_kv[slot_id].phy + (m * ATTN_WIN_PAD * DS41_KV_DIM * 2) as u64,
            self.mtp_draft_kv.phy,
            b.attn_order.phy,
            b.attn_mask.phy,
            self.sinks_b6.phy + (m * ATTN_HEADS_TP4 * MTP_B_EXEC * 4) as u64,
            self.scmm.attn_scale.phy,
            b.o.phy,
            b.attn_scratch.phy + off_p as u64,
            b.attn_scratch.phy + off_top as u64,
            b.attn_scratch.phy + off_tot as u64,
        ]
    }

    fn attn_out_addrs(&self, b: &DynCmm, m: usize) -> [u64; 10] {
        let pw = &self.manifest.layers[m];
        [
            b.o.phy,
            b.rope_ctrl.phy + OFF_PLAIN_COS as u64,
            b.rope_ctrl.phy + OFF_PLAIN_SINI as u64,
            self.scmm.rope_swap.phy,
            pw.wo_a[0].w,
            pw.wo_a[0].s,
            pw.wo_b.w,
            pw.wo_b.s,
            b.out_hid.phy,
            b.ao_mid.phy,
        ]
    }

    /// Runs 3-layer DSpark draft block and caches `draft_logits`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_draft_block(
        &mut self,
        pool: &tessera_ax8860::qwen4::pool::ThreadPool,
        db: &mut TurboDoorbell,
        b: &mut DynCmm,
        ch: &DeviceWorkerChannel,
        plain_rope: &RopeTable,
        lm_head: &[PhyProj],
        rank: usize,
        world: usize,
        slot_id: usize,
        start_pos: usize,
        seed_embed: &[u16],
        noise_embed: &[u16],
    ) -> Result<(), String> {
        let k_blk = self.mtp_cfg.dspark_block_size;
        let dim = DS41_HIDDEN;
        let hd = DS41_KV_DIM;
        let hc = self.mtp_cfg.hc_mult;
        let n_mtp = self.mtp_cfg.n_layers;

        db.switch_batch(MTP_B_EXEC, ch)?;

        // Upload `[seed_embed, noise_embed * 4, 0]` replicated across 4 mHC streams.
        {
            let h_all = unsafe {
                std::slice::from_raw_parts_mut(b.hyper.vir as *mut f32, MTP_B_EXEC * hc * dim)
            };
            h_all.fill(0.0);
            for r in 0..k_blk {
                let emb = if r == 0 { seed_embed } else { noise_embed };
                for c in 0..hc {
                    let off = (r * hc + c) * dim;
                    bf16_to_f32_slice(emb, &mut h_all[off..off + dim]);
                }
            }
        }
        b.hyper.flush_fast(MTP_B_EXEC * hc * dim * 4)?;
        b.out_hid.as_u16_mut(MTP_B_EXEC * dim).fill(0);
        b.out_hid.flush_fast(MTP_B_EXEC * dim * 2)?;

        // Write RoPE tables for draft block positions.
        {
            let rd = self.mtp_cfg.rope_head_dim;
            let half = rd / 2;
            let base = b.rope_ctrl.vir as *mut u8;
            unsafe {
                let pc = base.add(OFF_PLAIN_COS) as *mut f32;
                let psf = base.add(OFF_PLAIN_SINF) as *mut f32;
                let psi = base.add(OFF_PLAIN_SINI) as *mut f32;
                for r in 0..MTP_B_EXEC {
                    let pos_r = if r < k_blk { start_pos + 1 + r } else { 0 };
                    let (rc, rs) = plain_rope.slice(pos_r);
                    for j in 0..half {
                        *pc.add(r * rd + 2 * j) = rc[j];
                        *pc.add(r * rd + 2 * j + 1) = rc[j];
                        *psf.add(r * rd + 2 * j) = -rs[j];
                        *psf.add(r * rd + 2 * j + 1) = rs[j];
                        *psi.add(r * rd + 2 * j) = rs[j];
                        *psi.add(r * rd + 2 * j + 1) = -rs[j];
                    }
                }
            }
            b.rope_ctrl
                .flush_fast(OFF_PLAIN_SINI + MTP_B_EXEC * rd * 4)?;
        }

        let mut attn_pre = vec![[0.0f32; 4]; k_blk];
        let mut attn_post = vec![[0.0f32; 4]; k_blk];
        let mut attn_comb_t = vec![HC_EYE_4X4; k_blk];
        let mut ffn_pre = vec![[1.0f32, 0.0, 0.0, 0.0]; k_blk];
        let mut ffn_post = vec![[0.0f32; 4]; k_blk];
        let mut ffn_comb_t = vec![HC_EYE_4X4; k_blk];
        let dummy_reqs: Vec<SlotStepReq> = (0..k_blk)
            .map(|r| SlotStepReq {
                slot_id: slot_id as u32,
                pos: (start_pos + 1 + r) as u32,
                is_bos: false,
                embed: Vec::new(),
                engrams: Vec::new(),
            })
            .collect();
        let n_win = (start_pos + 1).min(self.mtp_cfg.window_size);
        let sel_idxs: Vec<usize> = (0..k_blk).collect();

        let mut prefetched = false;
        for m in 0..n_mtp {
            if !prefetched {
                write_hc_ctrl_buf(
                    &mut b.hc_ctrl,
                    MTP_B_EXEC,
                    k_blk,
                    &ffn_post,
                    &ffn_comb_t,
                    &ffn_pre,
                );
                let hy = self.hyper_addrs(b, self.manifest.layers[m].hc_attn_proj.w, 2 * m);
                let ai = self.attn_in_addrs(b, m);
                db.exec_hyper_attn_in(&mut b.tbl, &hy, &ai, None)?;
            }
            prefetched = false;

            let cw = &self.cpu_layers[m];
            read_hc_mixes_par(
                pool,
                &b.hc_mixes,
                k_blk,
                &cw.hc_attn_scale,
                &cw.hc_attn_base,
                hc,
                self.mtp_cfg.hc_sinkhorn_iters,
                self.mtp_cfg.hc_eps,
                &mut attn_pre,
                &mut attn_post,
                &mut attn_comb_t,
            );
            b.kv.inval_fast(k_blk * hd * 2)?;
            {
                let kv_raw = b.kv.as_u16_mut(k_blk * hd);
                let dst_all = self.mtp_draft_kv.as_u16_mut(ATTN_WIN_PAD * hd);
                for r in 0..k_blk {
                    quant_fp8_row(
                        &kv_raw[r * hd..(r + 1) * hd],
                        &mut dst_all[r * hd..(r + 1) * hd],
                    );
                }
            }
            self.mtp_draft_kv.flush_slice_fast(0, k_blk * hd * 2)?;

            write_attn_meta(
                &mut b.attn_order,
                &mut b.attn_mask,
                MTP_B_EXEC,
                n_win,
                &sel_idxs,
            );
            write_hc_ctrl_buf(
                &mut b.hc_ctrl,
                MTP_B_EXEC,
                k_blk,
                &attn_post,
                &attn_comb_t,
                &attn_pre,
            );
            let at = self.attn_rows_addrs(b, slot_id, m);
            let ao = self.attn_out_addrs(b, m);
            let ffn_hy = self.hyper_addrs(b, self.manifest.layers[m].hc_ffn_proj.w, 2 * m + 1);
            let gp = self.manifest.layers[m].gate_proj;
            let gate_a = [b.hid.phy, gp.w, gp.s, gp.f, b.kv.phy];
            if db.is_c2c {
                db.exec_doorbell_a_rows(&mut b.tbl, &at, &ao, Some((&ffn_hy, &gate_a)))?;
            } else {
                db.exec_doorbell_a_rows(&mut b.tbl, &at, &ao, None)?;
                b.out_hid.inval_fast(MTP_B_EXEC * dim * 2)?;
                host_all_reduce_bf16(ch, b.out_hid.as_u16_mut(MTP_B_EXEC * dim))?;
                b.out_hid.flush_fast(MTP_B_EXEC * dim * 2)?;
                db.exec_hyper_and_gate(&mut b.tbl, &ffn_hy, &gate_a)?;
            }

            let cw = &self.cpu_layers[m];
            read_hc_mixes_par(
                pool,
                &b.hc_mixes,
                k_blk,
                &cw.hc_ffn_scale,
                &cw.hc_ffn_base,
                hc,
                self.mtp_cfg.hc_sinkhorn_iters,
                self.mtp_cfg.hc_eps,
                &mut ffn_pre,
                &mut ffn_post,
                &mut ffn_comb_t,
            );
            b.kv.inval_fast(MTP_B_EXEC * hd * 2)?;
            let pw = &self.manifest.layers[m];
            let (max_sl, jobs) = build_split_expert_plan(
                Some(pool),
                b.kv.as_u16_mut(MTP_B_EXEC * hd),
                &cw.gate_bias,
                &self.mtp_cfg,
                &dummy_reqs,
                &[],
                rank,
                world,
                &self.slice_ranges,
                &pw.exp_s_gate,
                &pw.exp_s_up,
                &pw.exp_s_down,
            );
            let exp_base = pw.exp_gu_w;
            if db.is_c2c && m + 1 < n_mtp {
                let nm = m + 1;
                write_hc_ctrl_buf(
                    &mut b.hc_ctrl,
                    MTP_B_EXEC,
                    k_blk,
                    &ffn_post,
                    &ffn_comb_t,
                    &ffn_pre,
                );
                let nhy = self.hyper_addrs(b, self.manifest.layers[nm].hc_attn_proj.w, 2 * nm);
                let nai = self.attn_in_addrs(b, nm);
                db.exec_split_experts(
                    &mut b.tbl,
                    exp_base,
                    MTP_B_EXEC,
                    b.hid.phy,
                    b.out_hid.phy,
                    b.moe_parts.phy,
                    max_sl,
                    &jobs,
                    Some((&nhy, &nai, None)),
                )?;
                prefetched = true;
            } else {
                db.exec_split_experts(
                    &mut b.tbl,
                    exp_base,
                    MTP_B_EXEC,
                    b.hid.phy,
                    b.out_hid.phy,
                    b.moe_parts.phy,
                    max_sl,
                    &jobs,
                    None,
                )?;
                if !db.is_c2c {
                    b.out_hid.inval_fast(MTP_B_EXEC * dim * 2)?;
                    host_all_reduce_bf16(ch, b.out_hid.as_u16_mut(MTP_B_EXEC * dim))?;
                    b.out_hid.flush_fast(MTP_B_EXEC * dim * 2)?;
                }
            }
        }

        // Final MTP norm (`mtp.2.norm`) + shared `lm_head_tp4` -> cache `draft_logits[0..5]`.
        write_hc_ctrl_buf(
            &mut b.hc_ctrl,
            MTP_B_EXEC,
            k_blk,
            &ffn_post,
            &ffn_comb_t,
            &ffn_pre,
        );
        let final_hy = self.hyper_addrs(b, self.manifest.layers[0].hc_attn_proj.w, 2 * n_mtp);
        for (ch_idx, &lmp) in lm_head.iter().enumerate().take(DS41_VOCAB_CHUNKS) {
            if ch_idx == 0 {
                let lm_a = [b.hid.phy, lmp.w, lmp.s, lmp.f, b.logits.phy];
                db.exec_hyper_and_lm(&mut b.tbl, &final_hy, &lm_a)?;
            } else {
                db.exec_nvfp4(&mut b.tbl, b.hid.phy, lmp, b.logits.phy)?;
            }
            b.logits.inval_fast(k_blk * DS41_VOCAB_CHUNK * 2)?;
            let row_off = ch_idx * DS41_VOCAB_CHUNK;
            let valid = DS41_VOCAB_CHUNK.min(DS41_VOCAB_TP4_RAW.saturating_sub(row_off));
            let logits = b.logits.as_u16_mut(k_blk * DS41_VOCAB_CHUNK);
            for r in 0..k_blk {
                let src = &logits[r * DS41_VOCAB_CHUNK..r * DS41_VOCAB_CHUNK + valid];
                let dst = &mut self.draft_logits
                    [r * DS41_VOCAB_TP4_RAW + row_off..r * DS41_VOCAB_TP4_RAW + row_off + valid];
                dst.copy_from_slice(src);
            }
        }
        Ok(())
    }

    /// Runs one NPU Markov head step and returns local argmax.
    pub(crate) fn run_markov_step(
        &mut self,
        db: &mut TurboDoorbell,
        b: &mut DynCmm,
        rank: usize,
        step_i: usize,
        markov_embed: &[u16],
    ) -> Result<(u32, f32), String> {
        let m_in = b.kv.as_u16_mut(DS41_KV_DIM);
        m_in.fill(0);
        let n_copy = markov_embed.len().min(DS41_KV_DIM);
        m_in[..n_copy].copy_from_slice(&markov_embed[..n_copy]);
        b.kv.flush_fast(DS41_KV_DIM * 2)?;

        let v_base = rank * DS41_VOCAB_TP4_RAW;
        let mut best_id = v_base as u32;
        let mut best_val = f32::NEG_INFINITY;
        let base_logits =
            &self.draft_logits[step_i * DS41_VOCAB_TP4_RAW..(step_i + 1) * DS41_VOCAB_TP4_RAW];
        for ch_idx in 0..DS41_VOCAB_CHUNKS {
            let mp = self.manifest.markov_head[ch_idx];
            db.exec_mxfp8(&mut b.tbl, 8, b.kv.phy, mp, b.logits.phy)?;
            b.logits.inval_fast(DS41_VOCAB_CHUNK * 2)?;
            let row_off = ch_idx * DS41_VOCAB_CHUNK;
            let valid = DS41_VOCAB_CHUNK.min(DS41_VOCAB_TP4_RAW.saturating_sub(row_off));
            let bias = b.logits.as_u16_mut(DS41_VOCAB_CHUNK);
            for i in 0..valid {
                let val = bf16_to_f32(base_logits[row_off + i]) + bf16_to_f32(bias[i]);
                let id = (v_base + row_off + i) as u32;
                if val > best_val || (val == best_val && id < best_id) {
                    best_val = val;
                    best_id = id;
                }
            }
        }
        Ok((best_id, best_val))
    }
}
