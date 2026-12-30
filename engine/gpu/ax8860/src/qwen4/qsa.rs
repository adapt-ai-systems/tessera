//! QSA full-attention indexer, 6-flag NPU attend, and CPU fallback.

use super::dflash::{DFLASH_TARGETS, DflashTap};
use super::doorbell::{
    B32_GROUPS, CmmBuf, LM_CHUNK_ROWS, LM_CHUNKS, MAX_BATCH, QSA_CONTEXT, QSA_OUT_ROWS,
};
use super::gguf::{GgufFile, bf16_to_f32};
use super::math::{
    apply_rope, argmax_bf16, bf16_to_f16_slice, bf16_to_f32_slice, dot_f32, flush_range,
    inval_range, qsa_attend_4h, qsa_attend_tile, qsa_gate_bf16, rms_rope_bf16, rms_rope_f16,
};
use super::target::{TargetModel, VerifyLog, VerifyPerf};
use super::weights::{FullKvState, LayerKind, LayerState, Qwen4State, ResMixer};
use std::time::Instant;

#[cfg(feature = "ax8860")]
#[allow(clippy::too_many_arguments)]
fn update_indexer(
    fst: &mut FullKvState,
    raw_all: &[u16],
    pos_start: usize,
    n_rows: usize,
    idx_k_off: usize,
    idx_dim: usize,
    comp: usize,
    half_rot: usize,
    eps: f32,
    idx_k_norm: &[f32],
    rope_cos: &[f32],
    rope_sin: &[f32],
) {
    fst.idx_k.truncate(pos_start * idx_dim);
    fst.blk_k.truncate((pos_start / comp) * idx_dim);
    let mut ik_buf = [0.0f32; 128];
    let ik_s = &mut ik_buf[..idx_dim];
    for r in 0..n_rows {
        let pos = pos_start + r;
        let raw = &raw_all[r * QSA_OUT_ROWS..(r + 1) * QSA_OUT_ROWS];
        let mut ss = 0.0f32;
        for j in 0..idx_dim {
            let v = bf16_to_f32(raw[idx_k_off + j]);
            ik_s[j] = v;
            ss += v * v;
        }
        let inv = (ss / (idx_dim as f32) + eps).sqrt().recip();
        for j in 0..idx_dim {
            ik_s[j] = ik_s[j] * inv * idx_k_norm[j];
        }
        apply_rope(
            ik_s,
            &rope_cos[pos * half_rot..(pos + 1) * half_rot],
            &rope_sin[pos * half_rot..(pos + 1) * half_rot],
        );
        fst.idx_k.extend_from_slice(ik_s);
        if (pos + 1).is_multiple_of(comp) {
            let (bs, inv_c) = ((pos + 1 - comp) * idx_dim, 1.0 / (comp as f32));
            for j in 0..idx_dim {
                let mut s = 0.0f32;
                for t in 0..comp {
                    s += fst.idx_k[bs + t * idx_dim + j];
                }
                fst.blk_k.push(s * inv_c);
            }
        }
    }
}

impl TargetModel {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_qsa_layer(
        &mut self,
        state: &mut Qwen4State,
        deferred: &mut Option<(&VerifyLog, usize, usize)>,
        i: usize,
        n_rows: usize,
        pos_start: usize,
        step_tbl: u64,
        use_npu_qsa: bool,
        qa_fl: &[(usize, i32)],
        next_chained: &mut bool,
        inj_a: &mut [[f32; 4]; MAX_BATCH],
        taps_out: &mut Option<(&mut Vec<f32>, DflashTap)>,
        tap_base: usize,
        perf: &mut VerifyPerf,
    ) -> Result<(), String> {
        let t_npu = Instant::now();
        let ResMixer::Full(ref fa) = self.layers[i].mixer else {
            unreachable!()
        };
        let (in_tbl, out_tbl) = (fa.in_proj.table.phy, fa.out_proj.table.phy);
        if !*next_chained {
            let qi = self.doorbell.cmds.qsa_in.clone();
            if self.use_npu_step {
                let sc = self.doorbell.cmds.step.clone();
                self.doorbell
                    .exec_many(&[(&sc, step_tbl), (&qi, in_tbl)], &[], || {})?;
            } else {
                let (mc, mt, iw) = (
                    self.doorbell.cmds.mix.clone(),
                    self.layers[i].attn_mix.table.phy,
                    &self.layers[i].attn_inject,
                );
                let (hc, hc_w, in_a) = (
                    self.cfg.hc_count,
                    self.cfg.hc_count * self.cfg.hidden_size,
                    self.scratch.in_8192.vir as usize,
                );
                self.doorbell
                    .exec_many(&[(&mc, mt), (&qi, in_tbl)], &[], || {
                        Self::run_inject_dots(&self.pool, in_a, n_rows, hc, hc_w, iw, inj_a);
                    })?;
            }
        }
        *next_chained = false;
        let (nh, nkv, hd, half_rot, idx_dim, comp, eps) = (
            self.cfg.num_heads,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            self.cfg.rotary_dim / 2,
            self.cfg.idx_head_dim,
            self.cfg.idx_compress,
            self.cfg.eps,
        );
        let (q_len, kv_len) = (nh * 2 * hd, nkv * hd);
        let idx_k_off = q_len + 2 * kv_len + self.cfg.idx_heads * idx_dim;
        let p10 = self.scratch.out_10240.vir as usize;
        let inv_off = if use_npu_qsa { q_len * 2 } else { 0 };
        self.pool.parallel_n(n_rows, |tid, nt| {
            let mut r = tid;
            while r < n_rows {
                unsafe {
                    inval_range(
                        (p10 as *const u8).add(r * QSA_OUT_ROWS * 2 + inv_off),
                        QSA_OUT_ROWS * 2 - inv_off,
                    )
                };
                r += nt;
            }
        });
        perf.qsa_npu_us += t_npu.elapsed().as_secs_f64() * 1e6;
        self.capture_mix_tap(i, n_rows, tap_base, taps_out)?;

        let ca_commit = Self::take_commit_target(&self.cfg, deferred, 0, Some(i + 1));
        let raw_all =
            unsafe { std::slice::from_raw_parts(p10 as *const u16, n_rows * QSA_OUT_ROWS) };
        let ResMixer::Full(ref fa) = self.layers[i].mixer else {
            unreachable!()
        };
        if use_npu_qsa {
            let t_cpu = Instant::now();
            let (ka, va) = (
                self.step_layers[i].qsa_k.as_ref().unwrap().vir as usize,
                self.step_layers[i].qsa_v.as_ref().unwrap().vir as usize,
            );
            self.pool.parallel_n(n_rows * nkv, |tid, nt| {
                let mut task = tid;
                while task < n_rows * nkv {
                    let (r, kh) = (task >> 1, task & 1);
                    let pos = pos_start + r;
                    let raw = &raw_all[r * QSA_OUT_ROWS..(r + 1) * QSA_OUT_ROWS];
                    let off = (kh * QSA_CONTEXT + pos) * hd;
                    let kd =
                        unsafe { std::slice::from_raw_parts_mut((ka as *mut u16).add(off), hd) };
                    let vd =
                        unsafe { std::slice::from_raw_parts_mut((va as *mut u16).add(off), hd) };
                    rms_rope_bf16(
                        &raw[q_len + kh * hd..q_len + (kh + 1) * hd],
                        &fa.k_norm,
                        &self.rope_cos[pos * half_rot..(pos + 1) * half_rot],
                        &self.rope_sin[pos * half_rot..(pos + 1) * half_rot],
                        eps,
                        kd,
                    );
                    vd.copy_from_slice(
                        &raw[q_len + kv_len + kh * hd..q_len + kv_len + (kh + 1) * hd],
                    );
                    unsafe {
                        flush_range(kd.as_ptr().cast::<u8>(), hd * 2);
                        flush_range(vd.as_ptr().cast::<u8>(), hd * 2);
                    }
                    task += nt;
                }
            });
            perf.qsa_cpu_us += t_cpu.elapsed().as_secs_f64() * 1e6;

            let t_out = Instant::now();
            let (qa_c, bo_c, sr_c) = (
                self.doorbell.cmds.qsa_attend.clone(),
                self.doorbell.cmds.block_out.clone(),
                self.doorbell.cmds.step_router.clone(),
            );
            let (qa_tbl, mt) = (
                self.step_layers[i].qsa_table.as_ref().unwrap().phy,
                self.step_layers[i].mlp_step.phy,
            );
            let (cfg_r, pool_r, sl_r, ikn, rc, rs) = (
                &self.cfg,
                &self.pool,
                &self.step_layers,
                &fa.idx_k_norm,
                &self.rope_cos,
                &self.rope_sin,
            );
            let ov = || {
                if let Some((ps, pstr, pn, tl)) = ca_commit {
                    Self::commit_gdn(cfg_r, pool_r, state, &sl_r[tl], ps, pstr, tl, pn);
                }
                if let LayerState::Full(fst) = &mut state.layers[i] {
                    update_indexer(
                        fst, raw_all, pos_start, n_rows, idx_k_off, idx_dim, comp, half_rot, eps,
                        ikn, rc, rs,
                    );
                }
            };
            if self.use_npu_step {
                self.doorbell.exec_many(
                    &[(&qa_c, qa_tbl), (&bo_c, out_tbl), (&sr_c, mt)],
                    qa_fl,
                    ov,
                )?;
            } else {
                self.doorbell
                    .exec_many(&[(&qa_c, qa_tbl), (&bo_c, out_tbl)], qa_fl, ov)?;
            }
            perf.attn_out_us += t_out.elapsed().as_secs_f64() * 1e6;
        } else {
            self.run_qsa_cpu_fallback(
                state, i, n_rows, pos_start, raw_all, ca_commit, out_tbl, perf,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_qsa_cpu_fallback(
        &mut self,
        state: &mut Qwen4State,
        i: usize,
        n_rows: usize,
        pos_start: usize,
        raw_all: &[u16],
        ca_commit: Option<(usize, usize, usize, usize)>,
        out_tbl: u64,
        perf: &mut VerifyPerf,
    ) -> Result<(), String> {
        let t_cpu = Instant::now();
        let ResMixer::Full(ref fa) = self.layers[i].mixer else {
            unreachable!()
        };
        let LayerState::Full(fst) = &mut state.layers[i] else {
            unreachable!()
        };
        let (nh, nkv, hd, half_rot, idx_dim, comp, eps) = (
            self.cfg.num_heads,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            self.cfg.rotary_dim / 2,
            self.cfg.idx_head_dim,
            self.cfg.idx_compress,
            self.cfg.eps,
        );
        let (q_len, kv_len) = (nh * 2 * hd, nkv * hd);
        let idx_q_off = q_len + 2 * kv_len;
        let idx_k_off = idx_q_off + self.cfg.idx_heads * idx_dim;
        if fst.k_f16[0].len() < pos_start * hd {
            let (ka, va) = (
                self.step_layers[i].qsa_k.as_ref().unwrap().vir as usize,
                self.step_layers[i].qsa_v.as_ref().unwrap().vir as usize,
            );
            let bf = pos_start.min(QSA_CONTEXT);
            for kh in 0..nkv {
                fst.k_f16[kh].resize(bf * hd, 0);
                fst.v_f16[kh].resize(bf * hd, 0);
                let ks = unsafe {
                    std::slice::from_raw_parts(
                        (ka as *const u16).add(kh * QSA_CONTEXT * hd),
                        bf * hd,
                    )
                };
                let vs = unsafe {
                    std::slice::from_raw_parts(
                        (va as *const u16).add(kh * QSA_CONTEXT * hd),
                        bf * hd,
                    )
                };
                bf16_to_f16_slice(ks, &mut fst.k_f16[kh]);
                bf16_to_f16_slice(vs, &mut fst.v_f16[kh]);
            }
        }
        let new_elems = (pos_start + n_rows) * hd;
        for kh in 0..nkv {
            fst.k_f16[kh].resize(new_elems, 0);
            fst.v_f16[kh].resize(new_elems, 0);
        }
        let (kp, vp) = (
            [
                fst.k_f16[0].as_mut_ptr() as usize,
                fst.k_f16[1].as_mut_ptr() as usize,
            ],
            [
                fst.v_f16[0].as_mut_ptr() as usize,
                fst.v_f16[1].as_mut_ptr() as usize,
            ],
        );
        self.pool.parallel_n(n_rows * nkv, |tid, nt| {
            let mut task = tid;
            while task < n_rows * nkv {
                let (r, kh) = (task >> 1, task & 1);
                let pos = pos_start + r;
                let raw = &raw_all[r * QSA_OUT_ROWS..(r + 1) * QSA_OUT_ROWS];
                let kd = unsafe {
                    std::slice::from_raw_parts_mut((kp[kh] as *mut u16).add(pos * hd), hd)
                };
                let vd = unsafe {
                    std::slice::from_raw_parts_mut((vp[kh] as *mut u16).add(pos * hd), hd)
                };
                rms_rope_f16(
                    &raw[q_len + kh * hd..q_len + (kh + 1) * hd],
                    &fa.k_norm,
                    &self.rope_cos[pos * half_rot..(pos + 1) * half_rot],
                    &self.rope_sin[pos * half_rot..(pos + 1) * half_rot],
                    eps,
                    kd,
                );
                bf16_to_f16_slice(
                    &raw[q_len + kv_len + kh * hd..q_len + kv_len + (kh + 1) * hd],
                    vd,
                );
                task += nt;
            }
        });
        update_indexer(
            fst,
            raw_all,
            pos_start,
            n_rows,
            idx_k_off,
            idx_dim,
            comp,
            half_rot,
            eps,
            &fa.idx_k_norm,
            &self.rope_cos,
            &self.rope_sin,
        );

        let mut picked_rows: Vec<Option<Vec<usize>>> = Vec::with_capacity(n_rows);
        let (ih, blk_budget) = (self.cfg.idx_heads, self.cfg.idx_budget / comp);
        let mut iq_buf = vec![0.0f32; ih * idx_dim];
        for r in 0..n_rows {
            let (pos, seq_len) = (pos_start + r, pos_start + r + 1);
            if seq_len <= self.cfg.idx_budget {
                picked_rows.push(None);
                continue;
            }
            let raw = &raw_all[r * QSA_OUT_ROWS..(r + 1) * QSA_OUT_ROWS];
            for j in 0..ih * idx_dim {
                iq_buf[j] = bf16_to_f32(raw[idx_q_off + j]);
            }
            for hi in 0..ih {
                let qh = &mut iq_buf[hi * idx_dim..(hi + 1) * idx_dim];
                let inv = (dot_f32(qh, qh) / idx_dim as f32 + eps).sqrt().recip();
                for (q, &nw) in qh.iter_mut().zip(fa.idx_q_norm.iter()) {
                    *q = *q * inv * nw;
                }
                apply_rope(
                    qh,
                    &self.rope_cos[pos * half_rot..(pos + 1) * half_rot],
                    &self.rope_sin[pos * half_rot..(pos + 1) * half_rot],
                );
            }
            let nb = seq_len / comp;
            let mut bsc: Vec<(usize, f32)> = (0..nb)
                .map(|b| {
                    let bk = &fst.blk_k[b * idx_dim..(b + 1) * idx_dim];
                    let sc: f32 = (0..ih)
                        .map(|hi| dot_f32(&iq_buf[hi * idx_dim..(hi + 1) * idx_dim], bk).max(0.0))
                        .sum();
                    (b, sc)
                })
                .collect();
            bsc.sort_by(|a, b| b.1.total_cmp(&a.1));
            bsc.truncate(blk_budget);
            let mut toks = Vec::with_capacity(self.cfg.idx_budget + comp);
            for (b, _) in bsc {
                toks.extend(b * comp..(b + 1) * comp);
            }
            toks.extend(nb * comp..seq_len);
            toks.sort_unstable();
            toks.dedup();
            picked_rows.push(Some(toks));
        }

        let (scale, out_a) = (
            (hd as f32).sqrt().recip(),
            self.scratch.in_4096.vir as usize,
        );
        let kf = [&fst.k_f16[0][..], &fst.k_f16[1][..]];
        let vf = [&fst.v_f16[0][..], &fst.v_f16[1][..]];
        if pos_start + n_rows <= 2048 && picked_rows[0].is_none() {
            let (k_h, n_hg, n_rb) = (
                if n_rows <= 8 { 2 } else { 4 },
                if n_rows <= 8 { 4 } else { 2 },
                n_rows.div_ceil(4),
            );
            let total = n_rb * nkv * n_hg;
            self.pool.parallel_n(total, |tid, nt| {
                let (mut qt, mut ot, mut task) =
                    ([[[0u16; 256]; 4]; 4], [[[0u16; 256]; 4]; 4], tid);
                while task < total {
                    let (rb, rem) = (task / (nkv * n_hg), task % (nkv * n_hg));
                    let (kh, hg, r0) = (rem / n_hg, rem % n_hg, rb * 4);
                    let (n_sub, hb) = ((n_rows - r0).min(4), kh * 8 + hg * k_h);
                    for dr in 0..n_sub {
                        let (r, pos) = (r0 + dr, pos_start + r0 + dr);
                        let raw = &raw_all[r * QSA_OUT_ROWS..(r + 1) * QSA_OUT_ROWS];
                        for (h, qh) in qt.iter_mut().enumerate().take(k_h) {
                            let sb = (hb + h) * 2 * hd;
                            rms_rope_f16(
                                &raw[sb..sb + hd],
                                &fa.q_norm,
                                &self.rope_cos[pos * half_rot..(pos + 1) * half_rot],
                                &self.rope_sin[pos * half_rot..(pos + 1) * half_rot],
                                eps,
                                &mut qh[dr][..hd],
                            );
                        }
                    }
                    qsa_attend_tile(
                        &qt[..k_h],
                        n_sub,
                        kf[kh],
                        vf[kh],
                        pos_start + r0,
                        scale,
                        &mut ot[..k_h],
                    );
                    for dr in 0..n_sub {
                        let r = r0 + dr;
                        let raw = &raw_all[r * QSA_OUT_ROWS..(r + 1) * QSA_OUT_ROWS];
                        for (h, oh) in ot.iter().enumerate().take(k_h) {
                            let head = hb + h;
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_a as *mut u16).add(r * nh * hd + head * hd),
                                    hd,
                                )
                            };
                            qsa_gate_bf16(
                                &oh[dr][..hd],
                                &raw[head * 2 * hd + hd..head * 2 * hd + 2 * hd],
                                dst,
                            );
                        }
                        unsafe {
                            flush_range(
                                (out_a as *const u16)
                                    .add(r * nh * hd + hb * hd)
                                    .cast::<u8>(),
                                k_h * hd * 2,
                            )
                        };
                    }
                    task += nt;
                }
            });
        } else {
            self.pool.parallel_n(n_rows * nkv, |tid, nt| {
                let (mut q4, mut o4, mut task) = ([[0u16; 256]; 4], [[0u16; 256]; 4], tid);
                while task < n_rows * nkv {
                    let (r, kh) = (task >> 1, task & 1);
                    let pos = pos_start + r;
                    let raw = &raw_all[r * QSA_OUT_ROWS..(r + 1) * QSA_OUT_ROWS];
                    for sub in 0..2usize {
                        let hs = kh * 8 + sub * 4;
                        for (g, qg) in q4.iter_mut().enumerate() {
                            let sb = (hs + g) * 2 * hd;
                            rms_rope_f16(
                                &raw[sb..sb + hd],
                                &fa.q_norm,
                                &self.rope_cos[pos * half_rot..(pos + 1) * half_rot],
                                &self.rope_sin[pos * half_rot..(pos + 1) * half_rot],
                                eps,
                                &mut qg[..hd],
                            );
                        }
                        qsa_attend_4h(
                            &q4,
                            kf[kh],
                            vf[kh],
                            pos + 1,
                            picked_rows[r].as_deref(),
                            scale,
                            &mut o4,
                        );
                        for (g, og) in o4.iter().enumerate() {
                            let head = hs + g;
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_a as *mut u16).add(r * nh * hd + head * hd),
                                    hd,
                                )
                            };
                            qsa_gate_bf16(
                                &og[..hd],
                                &raw[head * 2 * hd + hd..head * 2 * hd + 2 * hd],
                                dst,
                            );
                        }
                    }
                    unsafe {
                        flush_range(
                            (out_a as *const u16)
                                .add(r * nh * hd + kh * 8 * hd)
                                .cast::<u8>(),
                            8 * hd * 2,
                        )
                    };
                    task += nt;
                }
            });
        }
        perf.qsa_cpu_us += t_cpu.elapsed().as_secs_f64() * 1e6;

        let t_out = Instant::now();
        let (bo, sr, mt) = (
            self.doorbell.cmds.block_out.clone(),
            self.doorbell.cmds.step_router.clone(),
            self.step_layers[i].mlp_step.phy,
        );
        let (cfg_r, pool_r, sl_r) = (&self.cfg, &self.pool, &self.step_layers);
        let ov = || {
            if let Some((ps, pstr, pn, tl)) = ca_commit {
                Self::commit_gdn(cfg_r, pool_r, state, &sl_r[tl], ps, pstr, tl, pn);
            }
        };
        if self.use_npu_step {
            self.doorbell
                .exec_many(&[(&bo, out_tbl), (&sr, mt)], &[], ov)?;
        } else {
            self.doorbell.exec_many(&[(&bo, out_tbl)], &[], ov)?;
        }
        perf.attn_out_us += t_out.elapsed().as_secs_f64() * 1e6;
        Ok(())
    }

    pub(super) fn embed_batch(
        &self,
        gguf: &GgufFile,
        tokens: &[u32],
        batch_cap: usize,
        pos_start: usize,
        use_npu_qsa: bool,
        qa_cols: usize,
    ) -> Result<(), String> {
        let (h, hc, hc_w, n_rows) = (
            self.cfg.hidden_size,
            self.cfg.hc_count,
            self.cfg.hc_count * self.cfg.hidden_size,
            tokens.len(),
        );
        let emb = gguf.tensor_bf16("token_embd.weight")?;
        let (ha, va, ca, sa) = (
            self.scratch.hyper_cmm.vir as usize,
            self.scratch.qsa_vis.vir as usize,
            self.scratch.qsa_cos.vir as usize,
            self.scratch.qsa_sin.vir as usize,
        );
        let half = self.cfg.rotary_dim / 2;
        self.pool.parallel_n(batch_cap, |tid, nt| {
            let mut r = tid;
            while r < batch_cap {
                let hyp =
                    unsafe { std::slice::from_raw_parts_mut((ha as *mut f32).add(r * hc_w), hc_w) };
                if r < n_rows {
                    let tid_t = tokens[r] as usize;
                    bf16_to_f32_slice(&emb[tid_t * h..(tid_t + 1) * h], &mut hyp[0..h]);
                    for s in 1..hc {
                        hyp.copy_within(0..h, s * h);
                    }
                } else {
                    hyp.fill(0.0);
                }
                if self.use_npu_step {
                    unsafe { flush_range(hyp.as_ptr().cast::<u8>(), hc_w * 4) };
                }
                if use_npu_qsa {
                    let pos = pos_start + r.min(n_rows - 1);
                    let vis = unsafe {
                        std::slice::from_raw_parts_mut(
                            (va as *mut u16).add(r * QSA_CONTEXT),
                            qa_cols,
                        )
                    };
                    let vl = (pos + 1).min(qa_cols);
                    vis[..vl].fill(0x3F80u16);
                    vis[vl..qa_cols].fill(0u16);
                    let cr = unsafe {
                        std::slice::from_raw_parts_mut((ca as *mut f32).add(r * half), half)
                    };
                    let sr = unsafe {
                        std::slice::from_raw_parts_mut((sa as *mut f32).add(r * half), half)
                    };
                    cr.copy_from_slice(&self.rope_cos[pos * half..(pos + 1) * half]);
                    sr.copy_from_slice(&self.rope_sin[pos * half..(pos + 1) * half]);
                    unsafe {
                        flush_range(vis.as_ptr().cast::<u8>(), qa_cols * 2);
                        flush_range(cr.as_ptr().cast::<u8>(), half * 4);
                        flush_range(sr.as_ptr().cast::<u8>(), half * 4);
                    }
                }
                r += nt;
            }
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_chain_b(
        &mut self,
        state: &mut Qwen4State,
        deferred: &mut Option<(&VerifyLog, usize, usize)>,
        i: usize,
        cur_slot: usize,
        gmask: u32,
        ngroups: usize,
        moe_tbl: u64,
        need_logits: bool,
        taps_out: &Option<(&mut Vec<f32>, DflashTap)>,
        next_chained: &mut bool,
        next_tap_only: &mut bool,
        final_chained: &mut bool,
        perf: &mut VerifyPerf,
    ) -> Result<(), String> {
        let t_moe = Instant::now();
        let exp_c = self.doorbell.cmds.experts.clone();
        let fbase = exp_c.flag_word.expect("experts flag");
        let (mut ef, mut nef) = ([(0usize, 0i32); B32_GROUPS], 0usize);
        for g in 0..ngroups {
            if (gmask >> g) & 1 != 0 {
                ef[nef] = (fbase + g, 1);
                nef += 1;
            }
        }
        let num_layers = self.cfg.num_layers;
        let chain_gdn = self.use_npu_step
            && i + 1 < num_layers
            && self.layers[i + 1].ple.is_none()
            && self.cfg.layer_types[i + 1] == LayerKind::Linear;
        if chain_gdn && let Some((plog, pacc, next_l)) = deferred.as_mut() {
            while *next_l <= i + 1 {
                let lidx = *next_l;
                *next_l += 1;
                if self.cfg.layer_types[lidx] == LayerKind::Linear {
                    let tc = Instant::now();
                    Self::commit_gdn(
                        &self.cfg,
                        &self.pool,
                        state,
                        &self.step_layers[lidx],
                        plog.slot_idx,
                        plog.stride,
                        lidx,
                        *pacc,
                    );
                    perf.gdn_commit_us += tc.elapsed().as_secs_f64() * 1e6;
                }
            }
        }
        let target = Self::take_commit_target(
            &self.cfg,
            deferred,
            if chain_gdn { i + 2 } else { i + 1 },
            None,
        );
        let (cfg_r, pool_r, sl_r) = (&self.cfg, &self.pool, &self.step_layers);
        let ov = || {
            if let Some((ps, pstr, pn, tl)) = target {
                Self::commit_gdn(cfg_r, pool_r, state, &sl_r[tl], ps, pstr, tl, pn);
            }
        };
        if self.use_npu_step && i + 1 < num_layers && self.layers[i + 1].ple.is_none() {
            let (st_c, next_st) = (self.doorbell.cmds.step.clone(), sl_r[i + 1].attn_step.phy);
            match &self.layers[i + 1].mixer {
                ResMixer::Linear(g) => {
                    let sn = &sl_r[i + 1].gdn_slots.as_ref().unwrap()[cur_slot];
                    let (gi, gv, gs, gsol, bo) = (
                        self.doorbell.cmds.gdn_in.clone(),
                        self.doorbell.cmds.gdn_conv.clone(),
                        self.doorbell.cmds.gdn_state.clone(),
                        self.doorbell.cmds.gdn_solve.clone(),
                        self.doorbell.cmds.block_out.clone(),
                    );
                    let need_tap = matches!(taps_out, Some((_, DflashTap::Mix)))
                        && DFLASH_TARGETS.contains(&i);
                    if need_tap {
                        self.doorbell.exec_many(
                            &[
                                (&exp_c, moe_tbl),
                                (&st_c, next_st),
                                (&gi, sn.in_table.phy),
                                (&gv, sn.conv_table.phy),
                                (&gs, sn.state_table.phy),
                                (&gsol, sn.solve_table.phy),
                                (&bo, g.out_proj.table.phy),
                            ],
                            &ef[..nef],
                            ov,
                        )?;
                        *next_tap_only = true;
                    } else {
                        let sr = self.doorbell.cmds.step_router.clone();
                        self.doorbell.exec_many(
                            &[
                                (&exp_c, moe_tbl),
                                (&st_c, next_st),
                                (&gi, sn.in_table.phy),
                                (&gv, sn.conv_table.phy),
                                (&gs, sn.state_table.phy),
                                (&gsol, sn.solve_table.phy),
                                (&bo, g.out_proj.table.phy),
                                (&sr, sl_r[i + 1].mlp_step.phy),
                            ],
                            &ef[..nef],
                            ov,
                        )?;
                        *next_tap_only = false;
                    }
                }
                ResMixer::Full(f) => {
                    let qi = self.doorbell.cmds.qsa_in.clone();
                    self.doorbell.exec_many(
                        &[
                            (&exp_c, moe_tbl),
                            (&st_c, next_st),
                            (&qi, f.in_proj.table.phy),
                        ],
                        &ef[..nef],
                        ov,
                    )?;
                    *next_tap_only = false;
                }
            }
            *next_chained = true;
        } else if self.use_npu_step && i + 1 == num_layers && need_logits {
            let (st_c, hd_c) = (
                self.doorbell.cmds.step.clone(),
                self.doorbell.cmds.head.clone(),
            );
            self.doorbell.exec_many(
                &[
                    (&exp_c, moe_tbl),
                    (&st_c, self.final_step.phy),
                    (&hd_c, self.lm_tables[0].phy),
                ],
                &ef[..nef],
                ov,
            )?;
            *final_chained = true;
        } else {
            self.doorbell
                .exec_many(&[(&exp_c, moe_tbl)], &ef[..nef], ov)?;
        }
        perf.experts_npu_us += t_moe.elapsed().as_secs_f64() * 1e6;
        Ok(())
    }

    pub(super) fn run_lm_head(
        &mut self,
        n_rows: usize,
        inj_b: &[[f32; 4]; MAX_BATCH],
        final_chained: bool,
        preds: &mut [u32; MAX_BATCH],
        perf: &mut VerifyPerf,
    ) -> Result<(), String> {
        let t_lm = Instant::now();
        let (vocab, mut best_ids, mut best_vals) = (
            self.cfg.vocab_size,
            [0u32; MAX_BATCH],
            [f32::NEG_INFINITY; MAX_BATCH],
        );
        let scan = |c_idx: usize,
                    buf: &CmmBuf,
                    bids: &mut [u32; MAX_BATCH],
                    bvals: &mut [f32; MAX_BATCH]|
         -> Result<(), String> {
            let rs = c_idx * LM_CHUNK_ROWS;
            let nv = (rs + LM_CHUNK_ROWS).min(vocab).saturating_sub(rs);
            if nv == 0 {
                return Ok(());
            }
            buf.inval_fast(n_rows * LM_CHUNK_ROWS * 2)?;
            let (ptr, bia, bva) = (
                buf.vir as usize,
                bids.as_mut_ptr() as usize,
                bvals.as_mut_ptr() as usize,
            );
            self.pool.parallel_n(n_rows, |tid, nt| {
                let mut r = tid;
                while r < n_rows {
                    let logits = unsafe {
                        std::slice::from_raw_parts((ptr as *const u16).add(r * LM_CHUNK_ROWS), nv)
                    };
                    let bi = unsafe { &mut *(bia as *mut u32).add(r) };
                    let bv = unsafe { &mut *(bva as *mut f32).add(r) };
                    argmax_bf16(logits, rs, bi, bv);
                    r += nt;
                }
            });
            Ok(())
        };
        let hd_c = self.doorbell.cmds.head.clone();
        if !final_chained {
            if self.use_npu_step {
                let st_c = self.doorbell.cmds.step.clone();
                self.doorbell.exec_many(
                    &[(&st_c, self.final_step.phy), (&hd_c, self.lm_tables[0].phy)],
                    &[],
                    || {},
                )?;
            } else {
                let th = Instant::now();
                self.hc_cpu_norm(
                    n_rows,
                    Some(&self.scratch.moe_y),
                    inj_b,
                    &self.final_mix.norm,
                )?;
                perf.hc_cpu_us += th.elapsed().as_secs_f64() * 1e6;
                let mc = self.doorbell.cmds.mix.clone();
                self.doorbell.exec_many(
                    &[
                        (&mc, self.final_mix.table.phy),
                        (&hd_c, self.lm_tables[0].phy),
                    ],
                    &[],
                    || {},
                )?;
            }
        }
        for c in 1..LM_CHUNKS {
            let prev = &self.scratch.lm_out[(c - 1) & 1];
            let mut res = Ok(());
            self.doorbell
                .exec_many(&[(&hd_c, self.lm_tables[c].phy)], &[], || {
                    res = scan(c - 1, prev, &mut best_ids, &mut best_vals);
                })?;
            res?;
        }
        scan(
            LM_CHUNKS - 1,
            &self.scratch.lm_out[(LM_CHUNKS - 1) & 1],
            &mut best_ids,
            &mut best_vals,
        )?;
        preds[..n_rows].copy_from_slice(&best_ids[..n_rows]);
        perf.lm_head_us += t_lm.elapsed().as_secs_f64() * 1e6;
        Ok(())
    }
}
