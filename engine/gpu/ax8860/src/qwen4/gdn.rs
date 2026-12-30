//! GDN, PLE, router packing, and deferred state commit passes.

use super::dflash::DflashTap;
use super::doorbell::{
    B8_EXPERTS, B8_GROUPS, B8_SLOTS, B32_BATCH, B32_EXPERTS, B32_GROUPS, B32_SLOTS, GDN_OUT_ROWS,
    MAX_BATCH, PLE_OUT_ROWS, ROUTER_ROUTES, encode_addr, select_slots,
};
use super::gguf::{GgufFile, bf16_to_f32, f32_to_bf16};
use super::math::{
    axpy_bf16, bf16_to_f16_slice, bf16_to_f32_slice, dot_f32, dsb_sy, fast_exp, flush_range,
    gdn_rankk_shadow, inval_range, ple_conv_add, sigmoid, signed_sqrt, sum_4core_scores,
    top8_scores,
};
use super::pool::ThreadPool;
use super::target::{TargetModel, VerifyLog, VerifyPerf};
use super::weights::{LayerKind, LayerState, Qwen4Config, Qwen4State, ResMixer, StepLayer};
use std::time::Instant;

impl TargetModel {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_ple_layer(
        &mut self,
        gguf: &GgufFile,
        state: &mut Qwen4State,
        verify_log: &mut VerifyLog,
        i: usize,
        n_rows: usize,
        batch_cap: usize,
        pos_start: usize,
        inj_b: &[[f32; 4]; MAX_BATCH],
        perf: &mut VerifyPerf,
    ) -> Result<(), String> {
        let t_ple = Instant::now();
        let (h, hc, hc_w, eps) = (
            self.cfg.hidden_size,
            self.cfg.hc_count,
            self.cfg.hc_count * self.cfg.hidden_size,
            self.cfg.eps,
        );
        let inv_h = (h as f32).recip();
        if self.use_npu_step {
            self.scratch.hyper_cmm.inval_fast(n_rows * hc_w * 4)?;
            self.scratch.gains_b.inval_fast(4 * batch_cap * 4)?;
        }
        self.scratch.moe_y.inval_fast(n_rows * h * 2)?;
        let gb = unsafe {
            std::slice::from_raw_parts(self.scratch.gains_b.vir as *const f32, 4 * batch_cap)
        };
        let (ha, ma) = (
            self.scratch.hyper_cmm.vir as usize,
            self.scratch.moe_y.vir as usize,
        );
        self.pool.parallel_n(n_rows * hc, |tid, nt| {
            let mut task = tid;
            while task < n_rows * hc {
                let (r, st) = (task / hc, task % hc);
                let hs = unsafe {
                    std::slice::from_raw_parts_mut((ha as *mut f32).add(r * hc_w + st * h), h)
                };
                let mr = unsafe { std::slice::from_raw_parts((ma as *const u16).add(r * h), h) };
                let g = if self.use_npu_step {
                    gb[st * batch_cap + r]
                } else {
                    inj_b[r][st]
                };
                axpy_bf16(hs, mr, g);
                task += nt;
            }
        });
        if !self.use_npu_step {
            let ple_r = self.ple_reader.as_ref().expect("ple_reader");
            let in_a = self.scratch.in_2048.vir as usize;
            let hist = &state.history;
            self.pool.parallel_n(n_rows, |tid, nt| {
                let (mut raw_ple, mut r) = ([0.0f32; 2048], tid);
                while r < n_rows {
                    let _ = ple_r.lookup(&gguf.file, &hist[..=pos_start + r], &mut raw_ple[..h]);
                    let dst =
                        unsafe { std::slice::from_raw_parts_mut((in_a as *mut u16).add(r * h), h) };
                    for d in 0..h {
                        dst[d] = f32_to_bf16(raw_ple[d]);
                    }
                    unsafe { flush_range(dst.as_ptr().cast::<u8>(), h * 2) };
                    r += nt;
                }
            });
        }
        verify_log.ple_n_rows = n_rows;
        let p_hist = (self.cfg.ple_conv_k - 1) * self.cfg.ple_dilation;
        if n_rows < p_hist {
            for r in 0..n_rows {
                let sw = (pos_start + r) % p_hist;
                verify_log.ple_backup[r * hc_w..(r + 1) * hc_w]
                    .copy_from_slice(&state.ple_hist[sw * hc_w..(sw + 1) * hc_w]);
            }
        } else {
            let n_all = state.ple_hist.len();
            verify_log.ple_backup[..n_all].copy_from_slice(&state.ple_hist);
        }

        let ple_w = self.layers[i].ple.as_ref().expect("ple weights");
        let (tbl, qn_a) = (
            ple_w.kv_proj.table.phy,
            self.ple_sc.q_n.as_mut_ptr() as usize,
        );
        let t_npu = Instant::now();
        let qsa_cmd = self.doorbell.cmds.qsa_in.clone();
        self.doorbell.exec_many(&[(&qsa_cmd, tbl)], &[], || {
            let hyp = unsafe { std::slice::from_raw_parts(ha as *const f32, n_rows * hc_w) };
            self.pool.parallel_n(n_rows * hc, |tid, nt| {
                let mut task = tid;
                while task < n_rows * hc {
                    let (r, s) = (task / hc, task % hc);
                    let src = &hyp[r * hc_w + s * h..r * hc_w + (s + 1) * h];
                    let ws = &ple_w.norm_query[s * h..(s + 1) * h];
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((qn_a as *mut f32).add(r * hc_w + s * h), h)
                    };
                    let inv = (dot_f32(src, src) * inv_h + eps).sqrt().recip();
                    for d in 0..h {
                        dst[d] = src[d] * inv * ws[d];
                    }
                    task += nt;
                }
            });
        })?;
        self.scratch
            .out_10240
            .inval_fast(n_rows * PLE_OUT_ROWS * 2)?;
        let npu_us = t_npu.elapsed().as_secs_f64() * 1e6;
        perf.ple_npu_us += npu_us;

        let raw_kv = unsafe {
            std::slice::from_raw_parts(
                self.scratch.out_10240.vir as *const u16,
                n_rows * PLE_OUT_ROWS,
            )
        };
        let (gv_a, gvn_a, inv_sh) = (
            self.ple_sc.gv.as_mut_ptr() as usize,
            self.ple_sc.gvn.as_mut_ptr() as usize,
            (h as f32).sqrt().recip(),
        );
        self.pool.parallel_n(n_rows * hc, |tid, nt| {
            let (mut ks, mut val, mut task) = ([0.0f32; 2048], [0.0f32; 2048], tid);
            while task < n_rows * hc {
                let (r, s) = (task / hc, task % hc);
                let row = &raw_kv[r * PLE_OUT_ROWS..(r + 1) * PLE_OUT_ROWS];
                bf16_to_f32_slice(&row[s * h..(s + 1) * h], &mut ks[..h]);
                bf16_to_f32_slice(&row[hc_w..hc_w + h], &mut val[..h]);
                let nk = &ple_w.norm_key[s * h..(s + 1) * h];
                let ik = (dot_f32(&ks[..h], &ks[..h]) * inv_h + eps).sqrt().recip();
                for d in 0..h {
                    ks[d] *= ik * nk[d];
                }
                let qn_s = unsafe {
                    std::slice::from_raw_parts((qn_a as *const f32).add(r * hc_w + s * h), h)
                };
                let gate = sigmoid(signed_sqrt(dot_f32(qn_s, &ks[..h]) * inv_sh));
                let gv_s = unsafe {
                    std::slice::from_raw_parts_mut((gv_a as *mut f32).add(r * hc_w + s * h), h)
                };
                for d in 0..h {
                    gv_s[d] = gate * val[d];
                }
                let nc = &ple_w.norm_conv[s * h..(s + 1) * h];
                let ic = (dot_f32(gv_s, gv_s) * inv_h + eps).sqrt().recip();
                let gvn_s = unsafe {
                    std::slice::from_raw_parts_mut((gvn_a as *mut f32).add(r * hc_w + s * h), h)
                };
                for d in 0..h {
                    gvn_s[d] = gv_s[d] * ic * nc[d];
                }
                task += nt;
            }
        });
        if n_rows >= p_hist {
            verify_log.ple_gvn[..n_rows * hc_w].copy_from_slice(&self.ple_sc.gvn[..n_rows * hc_w]);
        }
        let (dil, ksz, st_a) = (
            self.cfg.ple_dilation,
            self.cfg.ple_conv_k,
            state.ple_hist.as_mut_ptr() as usize,
        );
        let cw_t = &self.ple_conv_t;
        self.pool.parallel(|tid, nt| {
            let chunk = hc_w.div_ceil(nt);
            let (c0, c1) = (tid * chunk, (tid * chunk + chunk).min(hc_w));
            if c0 >= c1 {
                return;
            }
            let (len, cw_last) = (c1 - c0, &cw_t[(ksz - 1) * hc_w + c0..(ksz - 1) * hc_w + c1]);
            let mut prev: [(&[f32], &[f32]); 8] = [(&[], &[]); 8];
            for r in 0..n_rows {
                let (pos, mut np) = (pos_start + r, 0usize);
                for t in 0..(ksz - 1) {
                    let sb = (ksz - 1 - t) * dil;
                    if pos >= sb {
                        let ts = (pos - sb) % p_hist;
                        let old = unsafe {
                            std::slice::from_raw_parts(
                                (st_a as *const f32).add(ts * hc_w + c0),
                                len,
                            )
                        };
                        prev[np] = (old, &cw_t[t * hc_w + c0..t * hc_w + c1]);
                        np += 1;
                    }
                }
                let sw = pos % p_hist;
                let gv_r = unsafe {
                    std::slice::from_raw_parts((gv_a as *const f32).add(r * hc_w + c0), len)
                };
                let gvn_r = unsafe {
                    std::slice::from_raw_parts((gvn_a as *const f32).add(r * hc_w + c0), len)
                };
                let hd = unsafe {
                    std::slice::from_raw_parts_mut((ha as *mut f32).add(r * hc_w + c0), len)
                };
                let stw = unsafe {
                    std::slice::from_raw_parts_mut((st_a as *mut f32).add(sw * hc_w + c0), len)
                };
                ple_conv_add(gv_r, gvn_r, cw_last, &prev[..np], hd, stw);
            }
        });
        if self.use_npu_step {
            self.pool.parallel_n(n_rows, |tid, nt| {
                let mut r = tid;
                while r < n_rows {
                    unsafe { flush_range((ha as *const u8).add(r * hc_w * 4), hc_w * 4) };
                    r += nt;
                }
            });
        }
        perf.ple_cpu_us += (t_ple.elapsed().as_secs_f64() * 1e6 - npu_us).max(0.0);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_unchained_gdn(
        &mut self,
        gguf: &GgufFile,
        state: &mut Qwen4State,
        deferred: &mut Option<(&VerifyLog, usize, usize)>,
        i: usize,
        cur_slot: usize,
        n_rows: usize,
        pos_start: usize,
        step_tbl: u64,
        inj_a: &mut [[f32; 4]; MAX_BATCH],
        taps_out: &mut Option<(&mut Vec<f32>, DflashTap)>,
        tap_base: usize,
        perf: &mut VerifyPerf,
    ) -> Result<(), String> {
        if let Some((plog, pacc, next_l)) = deferred.as_mut() {
            while *next_l <= i {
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
        let t_npu = Instant::now();
        let ResMixer::Linear(ref gdn) = self.layers[i].mixer else {
            unreachable!()
        };
        let sl = &self.step_layers[i].gdn_slots.as_ref().expect("gdn slots")[cur_slot];
        let (gc, gv, gs, gsol, bo) = (
            self.doorbell.cmds.gdn_in.clone(),
            self.doorbell.cmds.gdn_conv.clone(),
            self.doorbell.cmds.gdn_state.clone(),
            self.doorbell.cmds.gdn_solve.clone(),
            self.doorbell.cmds.block_out.clone(),
        );
        let (it, ct, st, solt, ot) = (
            sl.in_table.phy,
            sl.conv_table.phy,
            sl.state_table.phy,
            sl.solve_table.phy,
            gdn.out_proj.table.phy,
        );
        if self.use_npu_step {
            let (step_c, sr_c, mt) = (
                self.doorbell.cmds.step.clone(),
                self.doorbell.cmds.step_router.clone(),
                self.step_layers[i].mlp_step.phy,
            );
            let pre_ple = i == 0 && self.ple_reader.is_some();
            let l1_commit = if i > 0 {
                Self::take_commit_target(&self.cfg, deferred, i + 1, Some(i + 1))
            } else {
                None
            };
            let (h, in_a, ple_r) = (
                self.cfg.hidden_size,
                self.scratch.in_2048.vir as usize,
                self.ple_reader.as_ref(),
            );
            let (cfg_r, pool_r, sl_r) = (&self.cfg, &self.pool, &self.step_layers);
            self.doorbell.exec_many(
                &[
                    (&step_c, step_tbl),
                    (&gc, it),
                    (&gv, ct),
                    (&gs, st),
                    (&gsol, solt),
                    (&bo, ot),
                    (&sr_c, mt),
                ],
                &[],
                || {
                    if pre_ple && let Some(pr) = ple_r {
                        let hist = &state.history;
                        pool_r.parallel_n(n_rows, |tid, nt| {
                            let (mut raw_p, mut r) = ([0.0f32; 2048], tid);
                            while r < n_rows {
                                let _ =
                                    pr.lookup(&gguf.file, &hist[..=pos_start + r], &mut raw_p[..h]);
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut((in_a as *mut u16).add(r * h), h)
                                };
                                for d in 0..h {
                                    dst[d] = f32_to_bf16(raw_p[d]);
                                }
                                unsafe { flush_range(dst.as_ptr().cast::<u8>(), h * 2) };
                                r += nt;
                            }
                        });
                    } else if let Some((ps, pstr, pn, tl)) = l1_commit {
                        Self::commit_gdn(cfg_r, pool_r, state, &sl_r[tl], ps, pstr, tl, pn);
                    }
                },
            )?;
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
            self.doorbell.exec_many(
                &[
                    (&mc, mt),
                    (&gc, it),
                    (&gv, ct),
                    (&gs, st),
                    (&gsol, solt),
                    (&bo, ot),
                ],
                &[],
                || Self::run_inject_dots(&self.pool, in_a, n_rows, hc, hc_w, iw, inj_a),
            )?;
            self.capture_mix_tap(i, n_rows, tap_base, taps_out)?;
        }
        perf.gdn_npu_us += t_npu.elapsed().as_secs_f64() * 1e6;
        Ok(())
    }

    pub(super) fn take_commit_target(
        cfg: &Qwen4Config,
        deferred: &mut Option<(&VerifyLog, usize, usize)>,
        min_l: usize,
        max_l: Option<usize>,
    ) -> Option<(usize, usize, usize, usize)> {
        let (plog, pacc, next_l) = deferred.as_mut()?;
        let lim = max_l.map_or(cfg.num_layers, |m| (m + 1).min(cfg.num_layers));
        while *next_l < lim && (*next_l < min_l || cfg.layer_types[*next_l] != LayerKind::Linear) {
            *next_l += 1;
        }
        if *next_l < lim {
            let tl = *next_l;
            *next_l += 1;
            Some((plog.slot_idx, plog.stride, *pacc, tl))
        } else {
            None
        }
    }

    pub(super) fn pack_router_experts(
        &mut self,
        i: usize,
        n_rows: usize,
        batch_cap: usize,
        perf: &mut VerifyPerf,
    ) -> (u32, usize, u64) {
        let t_rt = Instant::now();
        let sc_base = self.scratch.hc_scores.vir as usize;
        let raw_sc = unsafe {
            std::slice::from_raw_parts(sc_base as *const u16, 4 * batch_cap * ROUTER_ROUTES)
        };
        let layer = &self.layers[i];
        let (rt_gs, sh_gs, n_exp, stride) = (
            layer.mlp_mix.hc.route_gs_a,
            layer.mlp_mix.hc.route_gs_b,
            self.cfg.num_experts,
            batch_cap * ROUTER_ROUTES,
        );
        let (mut row_top, mut row_sh) = ([[(0usize, 0.0f32); 8]; MAX_BATCH], [0.0f32; MAX_BATCH]);
        let (rt_a, sh_a) = (row_top.as_mut_ptr() as usize, row_sh.as_mut_ptr() as usize);
        self.pool.parallel_n(n_rows, |tid, nt| {
            let (mut logits, mut r) = ([0.0f32; 256], tid);
            while r < n_rows {
                let ro = r * ROUTER_ROUTES;
                unsafe {
                    let p = sc_base as *const u16;
                    for c in 0..4usize {
                        inval_range(p.add(c * stride + ro).cast::<u8>(), (n_exp + 1) * 2);
                    }
                }
                sum_4core_scores(&raw_sc[ro..], stride, 0, n_exp, rt_gs, &mut logits);
                let sh_raw = bf16_to_f32(raw_sc[ro + 256])
                    + bf16_to_f32(raw_sc[stride + ro + 256])
                    + bf16_to_f32(raw_sc[2 * stride + ro + 256])
                    + bf16_to_f32(raw_sc[3 * stride + ro + 256]);
                unsafe { *(sh_a as *mut f32).add(r) = sigmoid(sh_raw * sh_gs) };
                let top = top8_scores(&logits[..n_exp]);
                let (m, mut sum_e, mut probs) = (top[0].1, 0.0f32, [0.0f32; 8]);
                for k in 0..8 {
                    probs[k] = fast_exp(top[k].1 - m);
                    sum_e += probs[k];
                }
                let inv = sum_e.recip();
                let dst = unsafe { &mut *(rt_a as *mut [(usize, f32); 8]).add(r) };
                for k in 0..8 {
                    dst[k] = (top[k].0, probs[k] * inv);
                }
                r += nt;
            }
        });

        let mut seen = [0u64; 4];
        for row in row_top.iter().take(n_rows) {
            for &(e, _) in row {
                seen[e >> 6] |= 1u64 << (e & 63);
            }
        }
        let (mut uniq, mut n_routed) = ([0usize; B32_SLOTS], 0usize);
        for (wi, &word) in seen.iter().enumerate() {
            let mut m = word;
            while m != 0 {
                uniq[n_routed] = (wi << 6) + m.trailing_zeros() as usize;
                n_routed += 1;
                m &= m - 1;
            }
        }
        let n_unique = n_routed + 1;
        uniq[n_routed] = 256;
        perf.routed_counts.push(n_routed as u16);
        perf.total_counts.push(n_unique as u16);

        let (mask, ng, slots, ns, max_e, sc_phy, sc_p, tb_phy, tb_p) = if batch_cap == B32_BATCH {
            let (m, sl, ns) = select_slots(n_unique, B32_EXPERTS / 32);
            (
                m,
                B32_GROUPS,
                sl,
                ns,
                B32_SLOTS,
                self.doorbell.moe_scales_b32.phy,
                self.doorbell.moe_scales_b32.vir as *mut u16,
                self.doorbell.moe_table_b32.phy,
                self.doorbell.moe_table_b32.vir as *mut i32,
            )
        } else {
            let (m, sl, ns) = select_slots(n_unique, B8_EXPERTS / 32);
            (
                m,
                B8_GROUPS,
                sl,
                ns,
                B8_SLOTS,
                self.doorbell.moe_scales.phy,
                self.doorbell.moe_scales.vir as *mut u16,
                self.doorbell.moe_table.phy,
                self.doorbell.moe_table.vir as *mut i32,
            )
        };
        let mut eid_slot = [0u16; 256];
        let (gu_w, gu_s, dn_w, dn_s) = (
            layer.experts_gu.w.phy,
            layer.experts_gu.scales.phy,
            layer.experts_dn.w.phy,
            layer.experts_dn.scales.phy,
        );
        let (gu_ws, gu_ss, dn_ws, dn_ss) = (
            layer.experts_gu.w_stride as u64,
            layer.experts_gu.s_stride as u64,
            layer.experts_dn.w_stride as u64,
            layer.experts_dn.s_stride as u64,
        );
        unsafe {
            let write_pair = |idx: usize, phy: u64| {
                let [lo, hi] = encode_addr(phy);
                core::ptr::write(tb_p.add(idx), lo);
                core::ptr::write(tb_p.add(idx + 1), hi);
            };
            write_pair(0, self.scratch.hc_y.phy);
            write_pair(2, sc_phy);
            write_pair(2 * (2 + 4 * max_e), self.scratch.moe_y.phy);
            write_pair(2 * (3 + 4 * max_e), self.scratch.moe_parts.phy);
            for k in 0..ns {
                let slot = slots[k];
                let sb = slot * (1 + batch_cap) * 16;
                for ro in 1..=batch_cap {
                    core::ptr::write(sc_p.add(sb + ro * 16), 0u16);
                }
                let (addrs, gs_v) = if k < n_unique && uniq[k] < 256 {
                    let eid = uniq[k];
                    eid_slot[eid] = slot as u16;
                    let eu = eid as u64;
                    (
                        [
                            gu_w + eu * gu_ws,
                            gu_s + eu * gu_ss,
                            dn_w + eu * dn_ws,
                            dn_s + eu * dn_ss,
                        ],
                        layer.experts_gu.expert_scales[eid],
                    )
                } else if k < n_unique {
                    let sh_dn = layer.shared_full.dn_gs;
                    for (r, &sh) in row_sh.iter().enumerate().take(n_rows) {
                        core::ptr::write(sc_p.add(sb + (1 + r) * 16), f32_to_bf16(sh * sh_dn));
                    }
                    (
                        [
                            layer.shared_full.gu_w.phy,
                            layer.shared_full.gu_s.phy,
                            layer.shared_full.dn_w.phy,
                            layer.shared_full.dn_s.phy,
                        ],
                        layer.shared_full.gu_gs,
                    )
                } else {
                    ([gu_w, gu_s, dn_w, dn_s], layer.experts_gu.expert_scales[0])
                };
                core::ptr::write(sc_p.add(sb), f32_to_bf16(gs_v));
                for (j, &phy) in addrs.iter().enumerate() {
                    write_pair(4 + slot * 8 + 2 * j, phy);
                }
            }
            for (r, row) in row_top.iter().enumerate().take(n_rows) {
                for &(eid, w) in row {
                    let idx = eid_slot[eid] as usize * (1 + batch_cap) * 16 + (1 + r) * 16;
                    core::ptr::write(
                        sc_p.add(idx),
                        f32_to_bf16(w * layer.experts_dn.expert_scales[eid]),
                    );
                }
            }
            dsb_sy();
        }
        perf.router_cpu_us += t_rt.elapsed().as_secs_f64() * 1e6;
        (mask, ng, tb_phy)
    }

    pub(super) fn commit_meta(
        cfg: &Qwen4Config,
        state: &mut Qwen4State,
        log: &VerifyLog,
        pos_start: usize,
        n_acc: usize,
    ) {
        let (hc_w, hd, idx_dim, comp) = (
            cfg.hc_count * cfg.hidden_size,
            cfg.head_dim,
            cfg.idx_head_dim,
            cfg.idx_compress,
        );
        if cfg.ple_layer_idx.is_some() {
            let p_hist = (cfg.ple_conv_k - 1) * cfg.ple_dilation;
            if log.ple_n_rows < p_hist {
                for r in n_acc..log.ple_n_rows {
                    let sw = (pos_start + r) % p_hist;
                    state.ple_hist[sw * hc_w..(sw + 1) * hc_w]
                        .copy_from_slice(&log.ple_backup[r * hc_w..(r + 1) * hc_w]);
                }
            } else {
                let n_all = state.ple_hist.len();
                state.ple_hist.copy_from_slice(&log.ple_backup[..n_all]);
                for r in 0..n_acc {
                    let sw = (pos_start + r) % p_hist;
                    state.ple_hist[sw * hc_w..(sw + 1) * hc_w]
                        .copy_from_slice(&log.ple_gvn[r * hc_w..(r + 1) * hc_w]);
                }
            }
        }
        let new_len = pos_start + n_acc;
        for lst in &mut state.layers {
            if let LayerState::Full(fst) = lst {
                for kh in 0..2 {
                    fst.k_f16[kh].truncate(new_len * hd);
                    fst.v_f16[kh].truncate(new_len * hd);
                }
                fst.idx_k.truncate(new_len * idx_dim);
                fst.blk_k.truncate((new_len / comp) * idx_dim);
            }
        }
        state.pos = new_len;
        state.history.truncate(new_len);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn commit_gdn(
        cfg: &Qwen4Config,
        pool: &ThreadPool,
        state: &mut Qwen4State,
        sl: &StepLayer,
        prev_slot: usize,
        stride: usize,
        layer_idx: usize,
        n_acc: usize,
    ) {
        let LayerState::Linear(gst) = &mut state.layers[layer_idx] else {
            return;
        };
        let (n_kh, n_vh, dk, dv) = (
            cfg.lin_key_heads,
            cfg.lin_val_heads,
            cfg.lin_key_dim,
            cfg.lin_val_dim,
        );
        let (kw, qkv_w) = (n_kh * dk, 2 * n_kh * dk + n_vh * dv);
        let st_cmm = sl.gdn_st.as_ref().expect("gdn_st");
        let ch_cmm = sl.gdn_chist.as_ref().expect("gdn_chist");
        let gs = &sl.gdn_slots.as_ref().expect("gdn_slots")[prev_slot];
        let (l2g_p, raw_p, kq_p, del_p) = (
            gs.log2g_cmm.vir as usize,
            gs.raw_cmm.vir as usize,
            gs.kq_cmm.vir as usize,
            gs.delta_cmm.vir as usize,
        );
        unsafe { inval_range(l2g_p as *const u8, n_acc * n_vh * 4) };
        let (ch_a, ssm_a, st_a, last, kq_rows) = (
            ch_cmm.vir as usize,
            gst.ssm_ptr as usize,
            st_cmm.vir as usize,
            n_acc - 1,
            2 * stride,
        );

        pool.parallel_n(n_kh, |tid, nt| {
            let (mut k_arr, mut kh) = ([[0u16; 128]; MAX_BATCH], tid);
            while kh < n_kh {
                let bases = [
                    (kh * dk, dk),
                    (kw + kh * dk, dk),
                    (2 * kw + kh * dv, dv),
                    (2 * kw + (kh + n_kh) * dv, dv),
                ];
                let (cp, rp) = (ch_a as *mut u16, raw_p as *const u16);
                unsafe {
                    for &(base, len) in &bases {
                        if n_acc >= 3 {
                            for si in 0..3usize {
                                let src = rp.add((n_acc - 3 + si) * GDN_OUT_ROWS + base);
                                inval_range(src.cast::<u8>(), len * 2);
                                let dst = cp.add(si * qkv_w + base);
                                std::ptr::copy_nonoverlapping(src, dst, len);
                                flush_range(dst.cast::<u8>(), len * 2);
                            }
                        } else if n_acc == 2 {
                            let (d0, d1, d2) =
                                (cp.add(base), cp.add(qkv_w + base), cp.add(2 * qkv_w + base));
                            let (s0, s1) = (rp.add(base), rp.add(GDN_OUT_ROWS + base));
                            inval_range(s0.cast::<u8>(), len * 2);
                            inval_range(s1.cast::<u8>(), len * 2);
                            std::ptr::copy(d2, d0, len);
                            std::ptr::copy_nonoverlapping(s0, d1, len);
                            std::ptr::copy_nonoverlapping(s1, d2, len);
                            for d in [d0, d1, d2] {
                                flush_range(d.cast::<u8>(), len * 2);
                            }
                        } else {
                            let (d0, d1, d2, s0) = (
                                cp.add(base),
                                cp.add(qkv_w + base),
                                cp.add(2 * qkv_w + base),
                                rp.add(base),
                            );
                            inval_range(s0.cast::<u8>(), len * 2);
                            std::ptr::copy(d1, d0, len);
                            std::ptr::copy(d2, d1, len);
                            std::ptr::copy_nonoverlapping(s0, d2, len);
                            for d in [d0, d1, d2] {
                                flush_range(d.cast::<u8>(), len * 2);
                            }
                        }
                    }
                }
                let kb = kh * kq_rows * dk;
                unsafe { inval_range((kq_p as *const u16).add(kb).cast::<u8>(), n_acc * dk * 2) };
                for (m, ka) in k_arr.iter_mut().enumerate().take(n_acc) {
                    let ks = unsafe {
                        std::slice::from_raw_parts((kq_p as *const u16).add(kb + m * dk), dk)
                    };
                    bf16_to_f16_slice(ks, ka);
                }
                let l2g = unsafe { std::slice::from_raw_parts(l2g_p as *const f32, n_acc * n_vh) };
                for sub in 0..2usize {
                    let (vh, npu_h) = (kh + sub * n_kh, 2 * kh + sub);
                    let db = npu_h * stride * dv;
                    unsafe {
                        inval_range((del_p as *const f32).add(db).cast::<u8>(), n_acc * dv * 4)
                    };
                    let dh = unsafe {
                        std::slice::from_raw_parts((del_p as *const f32).add(db), n_acc * dv)
                    };
                    let (lg_last, mut dm) = (l2g[last * n_vh + vh], [0.0f32; MAX_BATCH]);
                    for m in 0..n_acc {
                        dm[m] = (lg_last - l2g[m * n_vh + vh]).exp2();
                    }
                    let s_h = unsafe {
                        std::slice::from_raw_parts_mut(
                            (ssm_a as *mut u16).add(vh * dv * dk),
                            dv * dk,
                        )
                    };
                    let st_h = unsafe {
                        std::slice::from_raw_parts_mut(
                            (st_a as *mut u16).add(npu_h * dv * dk),
                            dv * dk,
                        )
                    };
                    for j in 0..dv {
                        let mut u = [0.0f32; MAX_BATCH];
                        for m in 0..n_acc {
                            u[m] = dm[m] * dh[m * dv + j];
                        }
                        gdn_rankk_shadow(
                            &mut s_h[j * dk..(j + 1) * dk],
                            &mut st_h[j * dk..(j + 1) * dk],
                            lg_last.exp2(),
                            &u[..n_acc],
                            &k_arr[..n_acc],
                        );
                    }
                    unsafe { flush_range(st_h.as_ptr().cast::<u8>(), dv * dk * 2) };
                }
                kh += nt;
            }
        });
    }
}
