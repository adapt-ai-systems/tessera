//! On-chip `aarch64` 2-doorbell-per-layer resident MXFP8 + 4-chip C2C batched DS4.1-Flash worker.

#[cfg(feature = "ax8860")]
use super::doorbell::{
    DS41_B4_BATCH, DS41_B16_BATCH, DS41_HIDDEN, DS41_INNER_RAW, DS41_KV_DIM, DS41_Q_RANK_RAW,
    DS41_Q_TP4, DS41_VOCAB_CHUNK, DS41_VOCAB_CHUNKS, DS41_VOCAB_TP4_RAW,
};
#[cfg(feature = "ax8860")]
use super::fast_cpu::{
    ATTN_HEADS_TP4, ATTN_WIN_PAD, DynCmm, HC_EYE_4X4, KvCmmSlot, OFF_HC_COMB, OFF_HC_POST,
    OFF_HC_PRE, OFF_HC_RAW, OFF_HC_SQ, OFF_HC_XSQ, OFF_PLAIN_COS, OFF_PLAIN_SINF, OFF_PLAIN_SINI,
    OFF_YARN_COS, OFF_YARN_SINF, OFF_YARN_SINI, StaticCmm, alloc_kv_slots, at_scratch_offs,
    open_turbo_doorbell, quant_fp8_row, read_hc_mixes_par, run_engram_on_hyper,
    run_sparse_comp_idx, write_attn_meta_buf, write_hc_ctrl_buf, write_rope_ctrl_buf,
};
#[cfg(feature = "ax8860")]
use super::mtp::{build_split_expert_plan, tp4_expert_slice_range};
#[cfg(feature = "ax8860")]
use super::mtp_worker::{MTP_B_EXEC, MtpWorkerState};
#[cfg(feature = "ax8860")]
use super::ops::{DS41_1214_GUARD, RopeTable, accum_bf16_par, store_bf16_par};
#[cfg(feature = "ax8860")]
use super::turbo_doorbell::TurboDoorbell;
#[cfg(feature = "ax8860")]
use super::turbo_host::batch_tier;
#[cfg(feature = "ax8860")]
use super::turbo_proto::{
    CpuLayer, MSG_MTP_COMMIT, MSG_MTP_DRAFT_REQ, MSG_MTP_MARKOV_REQ, MSG_MTP_VERIFY_REQ,
    MSG_PARK_RESIDENT, MSG_READY, MSG_RESET_SLOT, MSG_SHUTDOWN, MSG_STEP_BATCH_REQ, PhyManifest,
    Reader, SlotStepReq, StepProf, append_log_file, decode_mtp_commit, decode_mtp_draft_req,
    decode_mtp_markov_req, decode_step_req, encode_error, encode_step_resp_log, fmt_vec_bf16,
    fmt_vec_f32, host_all_reduce_bf16, recv_worker_init, update_top5_bf16,
};
#[cfg(feature = "ax8860")]
use super::weights::{Ds41Config, KvCaches, quant_win_kv};
#[cfg(feature = "ax8860")]
use crate::axcl_rt::DeviceWorkerChannel;
#[cfg(feature = "ax8860")]
use std::fmt::Write as _;
#[cfg(feature = "ax8860")]
use std::path::PathBuf;
#[cfg(feature = "ax8860")]
use std::sync::Arc;
#[cfg(feature = "ax8860")]
use std::time::Instant;
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::doorbell::CmmBuf;
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::doorbell::Context;
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::math::{argmax_bf16, bf16_to_f32_slice};
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::pool::ThreadPool;

#[cfg(feature = "ax8860")]
struct TurboState {
    cfg: Ds41Config,
    rank: usize,
    world: usize,
    max_batch: usize,
    max_seq_pad: usize,
    bos_guard: bool,
    debug_layer0: bool,
    profile: bool,
    manifest: PhyManifest,
    cpu_layers: Vec<CpuLayer>,
    kv_src_idx: Vec<usize>,
    slice_ranges: Vec<(usize, usize)>,
    db: TurboDoorbell,
    ch: Arc<DeviceWorkerChannel>,
    plain_rope: RopeTable,
    yarn_rope: RopeTable,
    slots: Vec<KvCaches>,
    kv_cmm: Vec<KvCmmSlot>,
    scmm: StaticCmm,
    b: DynCmm,
    pool: ThreadPool,
    mtp: Option<MtpWorkerState>,
}

#[cfg(feature = "ax8860")]
impl TurboState {
    fn norm_phy(&self, idx: usize) -> u64 {
        self.scmm.norms.phy + (idx * DS41_HIDDEN * 4) as u64
    }

    fn hyper_addrs(&self, proj_w_phy: u64, norm_idx: usize) -> [u64; 12] {
        [
            self.b.out_hid.phy,
            self.b.hc_ctrl.phy + OFF_HC_POST as u64,
            self.b.hc_ctrl.phy + OFF_HC_COMB as u64,
            self.b.hc_ctrl.phy + OFF_HC_PRE as u64,
            proj_w_phy,
            self.norm_phy(norm_idx),
            self.b.hid.phy,
            self.b.hc_mixes.phy,
            self.b.hyper.phy,
            self.b.hc_scratch.phy + OFF_HC_RAW as u64,
            self.b.hc_scratch.phy + OFF_HC_SQ as u64,
            self.b.hc_scratch.phy + OFF_HC_XSQ as u64,
        ]
    }

    fn rope_phys(&self, l: usize) -> (u64, u64, u64) {
        let base = self.b.rope_ctrl.phy;
        if self.cfg.compress_ratios[l] > 0 {
            (
                base + OFF_YARN_COS as u64,
                base + OFF_YARN_SINF as u64,
                base + OFF_YARN_SINI as u64,
            )
        } else {
            (
                base + OFF_PLAIN_COS as u64,
                base + OFF_PLAIN_SINF as u64,
                base + OFF_PLAIN_SINI as u64,
            )
        }
    }

    fn attn_in_addrs(&self, l: usize) -> [u64; 17] {
        let pw = &self.manifest.layers[l];
        let (cos_p, sinf_p, _) = self.rope_phys(l);
        [
            self.b.hid.phy,
            pw.wq_a.w,
            pw.wq_a.s,
            pw.wkv.w,
            pw.wkv.s,
            self.scmm.qnorms.phy + (l * DS41_Q_RANK_RAW * 4) as u64,
            self.scmm.kvnorms.phy + (l * DS41_KV_DIM * 4) as u64,
            pw.wq_b.w,
            pw.wq_b.s,
            cos_p,
            sinf_p,
            self.scmm.rope_swap.phy,
            self.b.q.phy,
            self.b.kv.phy,
            self.b.qrank.phy,
            self.b.qmid.phy,
            self.b.kvmid.phy,
        ]
    }

    fn attn_addrs(&self, l: usize, b: usize, sid: usize) -> [u64; 11] {
        let row_bytes = (DS41_Q_TP4 * 2) as u64;
        let recent_phy = self.kv_cmm[sid].win_kv.phy + (l * ATTN_WIN_PAD * DS41_KV_DIM * 2) as u64;
        let comp_src = if self.cfg.compress_ratios[l] > 0 {
            self.kv_src_idx[self.slots[sid].shared_comp_l]
        } else {
            0
        };
        let older_phy =
            self.kv_cmm[sid].comp_kv.phy + (comp_src * self.max_seq_pad * DS41_KV_DIM * 2) as u64;
        let (off_p, off_top, off_tot) = at_scratch_offs(1);
        [
            self.b.q.phy + (b as u64) * row_bytes,
            recent_phy,
            older_phy,
            self.b.attn_order.phy,
            self.b.attn_mask.phy,
            self.scmm.sinks.phy + (l * ATTN_HEADS_TP4 * 4) as u64,
            self.scmm.attn_scale.phy,
            self.b.o.phy + (b as u64) * row_bytes,
            self.b.attn_scratch.phy + off_p as u64,
            self.b.attn_scratch.phy + off_top as u64,
            self.b.attn_scratch.phy + off_tot as u64,
        ]
    }

    fn attn_out_addrs(&self, l: usize) -> [u64; 10] {
        let pw = &self.manifest.layers[l];
        let (cos_p, _, sini_p) = self.rope_phys(l);
        [
            self.b.o.phy,
            cos_p,
            sini_p,
            self.scmm.rope_swap.phy,
            pw.wo_a[0].w,
            pw.wo_a[0].s,
            pw.wo_b.w,
            pw.wo_b.s,
            self.b.out_hid.phy,
            self.b.ao_mid.phy,
        ]
    }

    #[allow(clippy::too_many_arguments)]
    fn post_attn_cpu(
        &mut self,
        l: usize,
        reqs: &[SlotStepReq],
        b_exec: usize,
        same_slot_causal: bool,
        attn_pre: &mut [[f32; 4]],
        attn_post: &mut [[f32; 4]],
        attn_comb_t: &mut [[f32; 16]],
        idx_ran: bool,
        prof: &mut StepProf,
        dbg: bool,
        log: &mut String,
    ) -> Result<Vec<Vec<usize>>, String> {
        let (n, hd, ratio) = (reqs.len(), self.cfg.head_dim, self.cfg.compress_ratios[l]);
        let t0 = Instant::now();
        let cw = &self.cpu_layers[l];
        read_hc_mixes_par(
            &self.pool,
            &self.b.hc_mixes,
            n,
            &cw.hc_attn_scale,
            &cw.hc_attn_base,
            self.cfg.hc_mult,
            self.cfg.hc_sinkhorn_iters,
            self.cfg.hc_eps,
            attn_pre,
            attn_post,
            attn_comb_t,
        );
        self.b.kv.inval_fast(b_exec * hd * 2)?;
        if !same_slot_causal {
            let kv_raw = self.b.kv.as_u16_mut(b_exec * hd);
            let (nl, ws) = (self.cfg.n_layers, self.cfg.window_size);
            quant_win_kv(&self.pool, kv_raw, &mut self.kv_cmm, reqs, l, nl, ws, hd)?;
        }
        if dbg && l == 0 {
            self.b.hid.inval_fast(DS41_HIDDEN * 2)?;
            fmt_vec_bf16(log, "attn_norm", self.b.hid.as_u16_mut(DS41_HIDDEN));
            self.b.qrank.inval_fast(DS41_Q_RANK_RAW * 2)?;
            fmt_vec_bf16(log, "q_norm", self.b.qrank.as_u16_mut(DS41_Q_RANK_RAW));
        }
        prof.wkv += t0.elapsed().as_secs_f64() * 1e3;

        if ratio > 0 {
            run_sparse_comp_idx(
                &self.pool,
                &mut self.db,
                &mut self.b,
                &self.cfg,
                &self.manifest.layers[l],
                &self.cpu_layers[l],
                &mut self.slots,
                &mut self.kv_cmm,
                &self.kv_src_idx,
                &self.yarn_rope,
                self.mtp.as_mut().map(|m| &mut m.pool_snaps),
                l,
                reqs,
                b_exec,
                self.max_seq_pad,
                same_slot_causal,
                idx_ran,
                prof,
            )
        } else {
            Ok(Vec::new())
        }
    }

    fn host_reduce_hid(&mut self, b_exec: usize, prof: &mut StepProf) -> Result<(), String> {
        let t0 = Instant::now();
        let buf = self.b.out_hid.as_u16_mut(b_exec * self.cfg.dim);
        host_all_reduce_bf16(&self.ch, buf)?;
        self.b.out_hid.flush_fast(b_exec * self.cfg.dim * 2)?;
        prof.c2c_run += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    fn idx_q_opt(&self, l: usize, reqs: &[SlotStepReq]) -> Option<[u64; 4]> {
        let ratio = self.cfg.compress_ratios[l];
        if ratio == 0 {
            return None;
        }
        let iwq = self.manifest.layers[l].idx_wq?;
        if !reqs.iter().any(|r| (r.pos as usize + 1) / ratio > 0) {
            return None;
        }
        Some([self.b.qrank.phy, iwq.w, iwq.s, self.b.idxq.phy])
    }

    fn step_batch(
        &mut self,
        reqs: &[SlotStepReq],
        same_slot_causal: bool,
    ) -> Result<(Vec<(u32, f32)>, String), String> {
        let n = reqs.len();
        let b_exec = if same_slot_causal {
            if n == 0 || n > MTP_B_EXEC {
                return Err(format!("invalid verify batch {n}"));
            }
            if n <= DS41_B4_BATCH && self.max_batch >= 2 && self.mtp.is_none() {
                DS41_B4_BATCH
            } else {
                MTP_B_EXEC
            }
        } else {
            if n == 0 || n > self.max_batch {
                return Err(format!("invalid batch size {n} (max {})", self.max_batch));
            }
            if n > 4 && n <= 6 && self.mtp.is_some() && self.max_batch <= 6 {
                MTP_B_EXEC
            } else {
                batch_tier(n, self.max_batch)
            }
        };
        self.db.switch_batch(b_exec, &self.ch)?;
        if same_slot_causal && let Some(ref mut mtp) = self.mtp {
            let sid = reqs[0].slot_id as usize;
            mtp.snapshot_target_win_kv(
                &mut self.kv_cmm[sid],
                self.cfg.n_layers,
                self.cfg.window_size,
                reqs[0].pos as usize,
                n,
            )?;
            for ps in &mut mtp.pool_snaps {
                ps.clear();
            }
        }

        let dim = self.cfg.dim;
        let hc_mult = self.cfg.hc_mult;

        let t_step = Instant::now();
        let mut prof = StepProf::default();
        let mut log = String::new();
        let dbg = self.debug_layer0 && self.rank == 0;
        let do_prof = (self.profile || reqs[0].pos == 20 || reqs[0].pos == 80) && self.rank == 0;

        // Upload initial embeddings, zero scratch, fill RoPE tables.
        {
            let h_all = unsafe {
                std::slice::from_raw_parts_mut(self.b.hyper.vir as *mut f32, b_exec * hc_mult * dim)
            };
            h_all.fill(0.0);
            for (b, req) in reqs.iter().enumerate() {
                for c in 0..hc_mult {
                    let off = (b * hc_mult + c) * dim;
                    bf16_to_f32_slice(&req.embed, &mut h_all[off..off + dim]);
                }
            }
        }
        self.b.hyper.flush_fast(b_exec * hc_mult * dim * 4)?;
        self.b.out_hid.as_u16_mut(b_exec * dim).fill(0);
        self.b.out_hid.flush_fast(b_exec * dim * 2)?;
        write_rope_ctrl_buf(
            &mut self.b.rope_ctrl,
            &self.plain_rope,
            &self.yarn_rope,
            reqs,
            b_exec,
            self.cfg.rope_head_dim,
        );
        if dbg {
            let _ = writeln!(log, "[debug-L0] === pos={} n={n} ===", reqs[0].pos);
            fmt_vec_bf16(&mut log, "embed", &reqs[0].embed);
        }

        let mut attn_pre = vec![[0.0f32; 4]; n];
        let mut attn_post = vec![[0.0f32; 4]; n];
        let mut attn_comb_t = vec![HC_EYE_4X4; n];
        let mut ffn_pre = vec![[1.0f32, 0.0, 0.0, 0.0]; n];
        let mut ffn_post = vec![[0.0f32; 4]; n];
        let mut ffn_comb_t = vec![HC_EYE_4X4; n];
        let mut routed_f = vec![vec![0.0f32; dim]; n];

        let mut next_prefetched = false;
        let mut next_idx_ran = false;

        for l in 0..self.cfg.n_layers {
            if !next_prefetched {
                if let Some(eslot) = self.cfg.engram_slot(l)
                    && !self.manifest.layers[l].eng_wkv.is_empty()
                    && reqs[0].engrams.len() > eslot
                {
                    if l > 0 {
                        let t_hs = Instant::now();
                        write_hc_ctrl_buf(
                            &mut self.b.hc_ctrl,
                            b_exec,
                            n,
                            &ffn_post,
                            &ffn_comb_t,
                            &ffn_pre,
                        );
                        let hy = self.hyper_addrs(self.manifest.layers[l].hc_attn_proj.w, 2 * l);
                        self.db.exec_hyper_step(&mut self.b.tbl, &hy)?;
                        prof.hc_attn += t_hs.elapsed().as_secs_f64() * 1e3;
                    }
                    run_engram_on_hyper(
                        &self.pool,
                        &mut self.db,
                        &mut self.b,
                        &self.cfg,
                        &self.manifest.layers[l],
                        &self.cpu_layers[l],
                        eslot,
                        reqs,
                        b_exec,
                        &mut prof,
                    )?;
                    ffn_post.fill([0.0; 4]);
                    ffn_comb_t.fill(HC_EYE_4X4);
                }
                let t_in = Instant::now();
                write_hc_ctrl_buf(
                    &mut self.b.hc_ctrl,
                    b_exec,
                    n,
                    &ffn_post,
                    &ffn_comb_t,
                    &ffn_pre,
                );
                let hy = self.hyper_addrs(self.manifest.layers[l].hc_attn_proj.w, 2 * l);
                let ai = self.attn_in_addrs(l);
                let iq = self.idx_q_opt(l, reqs);
                self.db
                    .exec_hyper_attn_in(&mut self.b.tbl, &hy, &ai, iq.as_ref())?;
                next_idx_ran = iq.is_some();
                prof.wq_b += t_in.elapsed().as_secs_f64() * 1e3;
            }
            next_prefetched = false;
            if let Some(ref mut mtp) = self.mtp {
                mtp.capture_target_hidden(l, &mut self.b.hyper, n)?;
            }

            let causal_kv_copy: Vec<u16> = if same_slot_causal {
                let hd = self.cfg.head_dim;
                self.b.kv.inval_fast(b_exec * hd * 2)?;
                self.b.kv.as_u16_mut(n * hd).to_vec()
            } else {
                Vec::new()
            };
            let topk_rows = self.post_attn_cpu(
                l,
                reqs,
                b_exec,
                same_slot_causal,
                &mut attn_pre,
                &mut attn_post,
                &mut attn_comb_t,
                next_idx_ran,
                &mut prof,
                dbg,
                &mut log,
            )?;

            // Doorbell A: [attn (when B=1) -> attn_out(C2C AR) -> hyper_step(ffn) -> gate_proj]
            let t_a = Instant::now();
            write_hc_ctrl_buf(
                &mut self.b.hc_ctrl,
                b_exec,
                n,
                &attn_post,
                &attn_comb_t,
                &attn_pre,
            );
            let ao = self.attn_out_addrs(l);
            let ffn_hy = self.hyper_addrs(self.manifest.layers[l].hc_ffn_proj.w, 2 * l + 1);
            let gp = self.manifest.layers[l].gate_proj;
            let gate_a = [self.b.hid.phy, gp.w, gp.s, gp.f, self.b.kv.phy];

            if n == 1 && b_exec == 1 {
                let sid = reqs[0].slot_id as usize;
                let n_win = (reqs[0].pos as usize + 1).min(self.cfg.window_size);
                let ci = if self.cfg.compress_ratios[l] > 0 {
                    &self.slots[sid].shared_topk[..]
                } else {
                    &[]
                };
                write_attn_meta_buf(&mut self.b.attn_order, &mut self.b.attn_mask, n_win, ci);
                let (at, win_only) = (self.attn_addrs(l, 0, sid), n_win <= 256 && ci.len() <= 256);
                if self.db.is_c2c {
                    self.db.exec_doorbell_a(
                        &mut self.b.tbl,
                        Some(&at),
                        win_only,
                        &ao,
                        Some((&ffn_hy, &gate_a)),
                    )?;
                } else {
                    self.db
                        .exec_doorbell_a(&mut self.b.tbl, Some(&at), win_only, &ao, None)?;
                    self.b.out_hid.inval_fast(b_exec * dim * 2)?;
                    self.host_reduce_hid(b_exec, &mut prof)?;
                    self.db
                        .exec_hyper_and_gate(&mut self.b.tbl, &ffn_hy, &gate_a)?;
                }
            } else {
                let t_at = Instant::now();
                let hd = self.cfg.head_dim;
                let mut prev_meta: Option<(usize, &[usize])> = None;
                let (mut last_at, mut last_win) = ([0u64; 11], false);
                for (b, req) in reqs.iter().enumerate() {
                    let sid = req.slot_id as usize;
                    if same_slot_causal {
                        let wslot = (req.pos as usize) % self.cfg.window_size;
                        let row_off = (l * ATTN_WIN_PAD + wslot) * hd;
                        {
                            let dst = &mut self.kv_cmm[sid]
                                .win_kv
                                .as_u16_mut(self.cfg.n_layers * ATTN_WIN_PAD * hd)
                                [row_off..row_off + hd];
                            quant_fp8_row(&causal_kv_copy[b * hd..(b + 1) * hd], dst);
                        }
                        self.kv_cmm[sid]
                            .win_kv
                            .flush_slice_fast(row_off * 2, hd * 2)?;
                    }
                    let n_win = (req.pos as usize + 1).min(self.cfg.window_size);
                    let ci: &[usize] = if self.cfg.compress_ratios[l] > 0 {
                        if same_slot_causal && b < topk_rows.len() {
                            &topk_rows[b]
                        } else {
                            &self.slots[sid].shared_topk[..]
                        }
                    } else {
                        &[]
                    };
                    if prev_meta != Some((n_win, ci)) {
                        write_attn_meta_buf(
                            &mut self.b.attn_order,
                            &mut self.b.attn_mask,
                            n_win,
                            ci,
                        );
                        prev_meta = Some((n_win, ci));
                    }
                    let (at, short) = (self.attn_addrs(l, b, sid), n_win <= 256 && ci.len() <= 256);
                    if b + 1 < n {
                        self.db.exec_attn(&mut self.b.tbl, &at, short)?;
                    } else {
                        (last_at, last_win) = (at, short);
                    }
                }
                prof.attn_cpu += t_at.elapsed().as_secs_f64() * 1e3;
                let t_wo = Instant::now();
                if self.db.is_c2c {
                    self.db.exec_doorbell_a(
                        &mut self.b.tbl,
                        Some(&last_at),
                        last_win,
                        &ao,
                        Some((&ffn_hy, &gate_a)),
                    )?;
                } else {
                    self.db.exec_doorbell_a(
                        &mut self.b.tbl,
                        Some(&last_at),
                        last_win,
                        &ao,
                        None,
                    )?;
                    self.b.out_hid.inval_fast(b_exec * dim * 2)?;
                    self.host_reduce_hid(b_exec, &mut prof)?;
                    self.db
                        .exec_hyper_and_gate(&mut self.b.tbl, &ffn_hy, &gate_a)?;
                }
                prof.wo_ab += t_wo.elapsed().as_secs_f64() * 1e3;
            }
            if n == 1 && b_exec == 1 {
                prof.wo_ab += t_a.elapsed().as_secs_f64() * 1e3;
            }
            if dbg && l == 0 {
                self.b.out_hid.inval_fast(dim * 2)?;
                fmt_vec_bf16(&mut log, "attn_out", self.b.out_hid.as_u16_mut(dim));
            }

            // Decode FFN mHC mixes + MoE router logits.
            let t_rt = Instant::now();
            let cw = &self.cpu_layers[l];
            read_hc_mixes_par(
                &self.pool,
                &self.b.hc_mixes,
                n,
                &cw.hc_ffn_scale,
                &cw.hc_ffn_base,
                self.cfg.hc_mult,
                self.cfg.hc_sinkhorn_iters,
                self.cfg.hc_eps,
                &mut ffn_pre,
                &mut ffn_post,
                &mut ffn_comb_t,
            );
            self.b.kv.inval_fast(b_exec * DS41_KV_DIM * 2)?;
            let guard_ex = if self.bos_guard {
                DS41_1214_GUARD
                    .iter()
                    .find(|&&(gl, _)| gl == l)
                    .map_or(&[][..], |&(_, ex)| ex)
            } else {
                &[]
            };
            let pw = &self.manifest.layers[l];
            let (max_chip_slices, slice_jobs) = build_split_expert_plan(
                Some(&self.pool),
                self.b.kv.as_u16_mut(b_exec * DS41_KV_DIM),
                &self.cpu_layers[l].gate_bias,
                &self.cfg,
                reqs,
                guard_ex,
                self.rank,
                self.world,
                &self.slice_ranges,
                &pw.exp_s_gate,
                &pw.exp_s_up,
                &pw.exp_s_down,
            );
            prof.router += t_rt.elapsed().as_secs_f64() * 1e3;

            // Doorbell B: `split_experts` chained with next-layer preamble.
            let t_moe = Instant::now();
            let (_, exp_hi) = self.db.active_exp_limits();
            let exp_base = self.manifest.layers[l].exp_gu_w;
            let can_chain_next = self.db.is_c2c
                && max_chip_slices <= exp_hi
                && l + 1 < self.cfg.n_layers
                && !(self.cfg.engram_slot(l + 1).is_some()
                    && !self.manifest.layers[l + 1].eng_wkv.is_empty());

            if can_chain_next {
                let nl = l + 1;
                write_hc_ctrl_buf(
                    &mut self.b.hc_ctrl,
                    b_exec,
                    n,
                    &ffn_post,
                    &ffn_comb_t,
                    &ffn_pre,
                );
                let nhy = self.hyper_addrs(self.manifest.layers[nl].hc_attn_proj.w, 2 * nl);
                let nai = self.attn_in_addrs(nl);
                let niq = self.idx_q_opt(nl, reqs);
                self.db.exec_split_experts(
                    &mut self.b.tbl,
                    exp_base,
                    b_exec,
                    self.b.hid.phy,
                    self.b.out_hid.phy,
                    self.b.moe_parts.phy,
                    max_chip_slices,
                    &slice_jobs,
                    Some((&nhy, &nai, niq.as_ref())),
                )?;
                next_prefetched = true;
                next_idx_ran = niq.is_some();
                prof.moe_npu += t_moe.elapsed().as_secs_f64() * 1e3;
            } else if max_chip_slices <= exp_hi {
                self.db.exec_split_experts(
                    &mut self.b.tbl,
                    exp_base,
                    b_exec,
                    self.b.hid.phy,
                    self.b.out_hid.phy,
                    self.b.moe_parts.phy,
                    max_chip_slices,
                    &slice_jobs,
                    None,
                )?;
                prof.moe_npu += t_moe.elapsed().as_secs_f64() * 1e3;
                if !self.db.is_c2c {
                    self.b.out_hid.inval_fast(b_exec * dim * 2)?;
                    self.host_reduce_hid(b_exec, &mut prof)?;
                }
            } else {
                for r in &mut routed_f {
                    r.fill(0.0);
                }
                let n_chunks = max_chip_slices.div_ceil(exp_hi);
                for ch_idx in 0..n_chunks {
                    let start = ch_idx * exp_hi;
                    let end = (start + exp_hi).min(slice_jobs.len());
                    let sub_jobs = if start < slice_jobs.len() {
                        &slice_jobs[start..end]
                    } else {
                        &[]
                    };
                    let rem_max = max_chip_slices.saturating_sub(start).min(exp_hi);
                    self.db.exec_split_experts(
                        &mut self.b.tbl,
                        exp_base,
                        b_exec,
                        self.b.hid.phy,
                        self.b.out_hid.phy,
                        self.b.moe_parts.phy,
                        rem_max,
                        sub_jobs,
                        None,
                    )?;
                    self.b.out_hid.inval_fast(b_exec * dim * 2)?;
                    let out = self.b.out_hid.as_u16_mut(b_exec * dim);
                    accum_bf16_par(&self.pool, out, &mut routed_f, n, dim);
                }
                let out = self.b.out_hid.as_u16_mut(b_exec * dim);
                if b_exec > n {
                    out[n * dim..].fill(0);
                }
                store_bf16_par(&self.pool, &routed_f, out, n, dim);
                prof.moe_npu += t_moe.elapsed().as_secs_f64() * 1e3;
                if self.db.is_c2c {
                    self.b.out_hid.flush_fast(b_exec * dim * 2)?;
                } else {
                    self.host_reduce_hid(b_exec, &mut prof)?;
                }
            }
            if dbg && l == 0 {
                self.b.out_hid.inval_fast(dim * 2)?;
                fmt_vec_bf16(&mut log, "moe+sh_out", self.b.out_hid.as_u16_mut(dim));
            }
        }

        // Final mHC post+pre+RMSNorm + lm_head (4 chunks).
        let t_lm = Instant::now();
        write_hc_ctrl_buf(
            &mut self.b.hc_ctrl,
            b_exec,
            n,
            &ffn_post,
            &ffn_comb_t,
            &ffn_pre,
        );
        let final_hy = self.hyper_addrs(
            self.manifest.layers[0].hc_attn_proj.w,
            2 * self.cfg.n_layers,
        );
        let (v_base, mut top5) = (
            self.rank * DS41_VOCAB_TP4_RAW,
            [(0u32, f32::NEG_INFINITY); 5],
        );
        let (mut best_id, mut best_val) = (vec![v_base as u32; n], vec![f32::NEG_INFINITY; n]);
        for ch in 0..DS41_VOCAB_CHUNKS {
            let lmp = self.manifest.lm_head[ch];
            if ch == 0 {
                let lm_a = [self.b.hid.phy, lmp.w, lmp.s, lmp.f, self.b.logits.phy];
                self.db
                    .exec_hyper_and_lm(&mut self.b.tbl, &final_hy, &lm_a)?;
            } else {
                self.db
                    .exec_nvfp4(&mut self.b.tbl, self.b.hid.phy, lmp, self.b.logits.phy)?;
            }
            self.b.logits.inval_fast(b_exec * DS41_VOCAB_CHUNK * 2)?;
            let row_off = ch * DS41_VOCAB_CHUNK;
            let valid = DS41_VOCAB_CHUNK.min(DS41_VOCAB_TP4_RAW.saturating_sub(row_off));
            let logits = self.b.logits.as_u16_mut(b_exec * DS41_VOCAB_CHUNK);
            for b in 0..n {
                let sl = &logits[b * DS41_VOCAB_CHUNK..b * DS41_VOCAB_CHUNK + valid];
                if dbg && b == 0 {
                    update_top5_bf16(sl, v_base + row_off, &mut top5);
                }
                argmax_bf16(sl, v_base + row_off, &mut best_id[b], &mut best_val[b]);
            }
        }
        prof.lm_head += t_lm.elapsed().as_secs_f64() * 1e3;
        if !same_slot_causal
            && n == 1
            && let Some(ref mut mtp) = self.mtp
        {
            let (sid, pos) = (reqs[0].slot_id as usize, reqs[0].pos as usize);
            mtp.seed_mtp_kv_row(&mut self.db, &mut self.b, &self.plain_rope, sid, pos, 0)?;
        }
        if dbg {
            self.b.hyper.inval_fast(dim * 4)?;
            let h0 = unsafe { std::slice::from_raw_parts(self.b.hyper.vir as *const f32, dim) };
            fmt_vec_f32(&mut log, "final_h0", h0);
            let _ = writeln!(log, "[debug-L0] rank0_top5={top5:?}");
        }
        if do_prof {
            let line = prof.format(reqs[0].pos, n, b_exec, t_step.elapsed().as_secs_f64() * 1e3);
            let _ = writeln!(log, "{line}");
            append_log_file("/tmp/ds41_profile.log", &line);
        }
        Ok((best_id.into_iter().zip(best_val).collect(), log))
    }
}

/// Entry point for the on-chip AX8860P `ax8860_ds41_worker` process.
#[cfg(feature = "ax8860")]
pub fn run_worker(
    rank: usize,
    world: usize,
    cache_dir: Option<PathBuf>,
    threads: usize,
) -> Result<(), String> {
    let ch = Arc::new(DeviceWorkerChannel::open()?);
    let ch_panic = Arc::clone(&ch);
    std::panic::set_hook(Box::new(move |info| {
        let msg = format!("[rank {rank}] PANIC: {info}");
        append_log_file("/tmp/ds41_panic.log", &msg);
        append_log_file("/tmp/ds41_worker_err.txt", &msg);
        let _ = ch_panic.send_framed(&encode_error(&msg));
    }));
    let res = run_worker_inner(&ch, rank, world, cache_dir, threads);
    if let Err(ref e) = res {
        append_log_file("/tmp/ds41_worker_err.txt", &format!("[rank {rank}] {e}"));
        let _ = ch.send_framed(&encode_error(e));
    }
    res
}

#[cfg(feature = "ax8860")]
fn run_worker_inner(
    ch: &Arc<DeviceWorkerChannel>,
    rank: usize,
    world: usize,
    cache_dir: Option<PathBuf>,
    threads: usize,
) -> Result<(), String> {
    let Some(init) = recv_worker_init(ch)? else {
        return Ok(());
    };
    let (cmsg, manifest, cpu_layers, final_norm) =
        (init.cmsg, init.manifest, init.cpu_layers, init.final_norm);
    let mut cfg = Ds41Config::from_json(&cmsg.config_json)?;
    if cmsg.max_layers > 0 {
        cfg.n_layers = cfg.n_layers.min(cmsg.max_layers as usize);
    }
    if cpu_layers.len() != cfg.n_layers || manifest.layers.len() != cfg.n_layers {
        return Err(format!(
            "layer count mismatch: cfg={} manifest={} cpu={}",
            cfg.n_layers,
            manifest.layers.len(),
            cpu_layers.len()
        ));
    }

    let max_batch = (cmsg.max_batch as usize).clamp(1, DS41_B16_BATCH);
    let max_seq = cmsg.max_seq as usize;
    let max_seq_pad = max_seq.max(ATTN_WIN_PAD);
    let alloc_b = if cmsg.mtp {
        batch_tier(max_batch, max_batch).max(MTP_B_EXEC)
    } else {
        batch_tier(max_batch, max_batch)
    };

    let npu_ctx = Context::new(0).map_err(|e| format!("AX8860P npu ctx: {e}"))?;
    let out_bytes = alloc_b * DS41_HIDDEN * 2;
    let buf_out_hid = CmmBuf::alloc_cached(&npu_ctx, out_bytes)?;
    let db = open_turbo_doorbell(
        &npu_ctx,
        ch,
        &cmsg,
        rank,
        world,
        max_batch,
        buf_out_hid.phy,
        out_bytes,
        cache_dir,
    )?;

    let scmm = StaticCmm::upload(&npu_ctx, &cfg, &cpu_layers, &final_norm)?;
    let kv_init = alloc_kv_slots(&npu_ctx, &cfg, max_batch, max_seq, max_seq_pad)?;
    let (slots, kv_cmm, kv_src_idx) = (kv_init.slots, kv_init.kv_cmm, kv_init.kv_src_idx);
    let b = DynCmm::alloc(&npu_ctx, alloc_b, buf_out_hid)?;

    let plain_rope = RopeTable::build(
        cfg.rope_head_dim,
        max_seq,
        0,
        cfg.rope_theta,
        1.0,
        32.0,
        1.0,
    );
    let yarn_rope = RopeTable::build(
        cfg.rope_head_dim,
        max_seq,
        cfg.original_seq_len,
        cfg.compress_rope_theta,
        cfg.rope_factor,
        cfg.beta_fast,
        cfg.beta_slow,
    );

    let slice_ranges: Vec<(usize, usize)> = (0..=cfg.n_routed_experts)
        .map(|e| tp4_expert_slice_range(e, rank, world, DS41_INNER_RAW))
        .collect();

    let mtp = if let Some(mm) = init.mtp_manifest {
        Some(MtpWorkerState::new(
            &npu_ctx,
            &cfg,
            rank,
            world,
            max_batch,
            mm,
            init.mtp_cpu_layers,
            init.mtp_main_norm,
            init.mtp_final_norm,
        )?)
    } else {
        None
    };

    let pool = ThreadPool::new(threads.clamp(1, 12));
    let mut state = TurboState {
        cfg,
        rank,
        world,
        max_batch,
        max_seq_pad,
        bos_guard: cmsg.bos_guard,
        debug_layer0: cmsg.debug_layer0,
        profile: cmsg.profile,
        manifest,
        cpu_layers,
        kv_src_idx,
        slice_ranges,
        db,
        ch: Arc::clone(ch),
        plain_rope,
        yarn_rope,
        slots,
        kv_cmm,
        scmm,
        b,
        pool,
        mtp,
    };

    ch.send_framed(&[MSG_READY])?;
    loop {
        let frame = ch.recv_framed()?;
        let mut rd = Reader::new(&frame);
        match rd.u8()? {
            MSG_STEP_BATCH_REQ => {
                let reqs = decode_step_req(&mut rd)?;
                let (picks, log) = state.step_batch(&reqs, false)?;
                ch.send_framed(&encode_step_resp_log(&picks, &log))?;
            }
            MSG_MTP_VERIFY_REQ => {
                let reqs = decode_step_req(&mut rd)?;
                let (picks, log) = state.step_batch(&reqs, true)?;
                ch.send_framed(&encode_step_resp_log(&picks, &log))?;
            }
            MSG_MTP_DRAFT_REQ => {
                let (sid, start_pos, seed_e, noise_e) = decode_mtp_draft_req(&mut rd)?;
                let mtp = state.mtp.as_mut().ok_or("MTP not initialized")?;
                mtp.run_draft_block(
                    &state.pool,
                    &mut state.db,
                    &mut state.b,
                    &state.ch,
                    &state.plain_rope,
                    &state.manifest.lm_head,
                    state.rank,
                    state.world,
                    sid as usize,
                    start_pos as usize,
                    &seed_e,
                    &noise_e,
                )?;
                ch.send_framed(&[MSG_READY])?;
            }
            MSG_MTP_MARKOV_REQ => {
                let (step_i, emb) = decode_mtp_markov_req(&mut rd)?;
                let mtp = state.mtp.as_mut().ok_or("MTP not initialized")?;
                let pick =
                    mtp.run_markov_step(&mut state.db, &mut state.b, state.rank, step_i, &emb)?;
                ch.send_framed(&encode_step_resp_log(&[pick], ""))?;
            }
            MSG_MTP_COMMIT => {
                let (sid, start_pos, n_acc) = decode_mtp_commit(&mut rd)?;
                let mtp = state.mtp.as_mut().ok_or("MTP not initialized")?;
                mtp.commit_verify(
                    &mut state.db,
                    &mut state.b,
                    &state.plain_rope,
                    &mut state.kv_cmm[sid],
                    &mut state.slots[sid],
                    state.cfg.n_layers,
                    state.cfg.window_size,
                    sid,
                    start_pos,
                    n_acc,
                )?;
                ch.send_framed(&[MSG_READY])?;
            }
            MSG_RESET_SLOT => {
                let sid = rd.u32()? as usize;
                if sid < state.slots.len() {
                    state.slots[sid].reset();
                    if let Some(ref mut mtp) = state.mtp {
                        mtp.reset_slot(sid)?;
                    }
                }
            }
            MSG_PARK_RESIDENT => {
                state.db.stop_clean()?;
                ch.send_framed(&[MSG_READY])?;
            }
            MSG_SHUTDOWN => {
                let _ = state.db.stop_clean();
                let _ = ch.send_framed(&[MSG_READY]);
                break;
            }
            other => return Err(format!("worker step unexpected opcode {other:#x}")),
        }
    }
    Ok(())
}
