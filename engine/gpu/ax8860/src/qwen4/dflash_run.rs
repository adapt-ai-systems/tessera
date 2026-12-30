//! DFlash2 context injection, draft block pass, and lattice selector.

use super::dflash::{
    DFLASH_BLOCK, DFLASH_DRAFT_LEN, DFLASH_HEAD_DIM, DFLASH_HIDDEN, DFLASH_KV_HEADS, DFLASH_LAYERS,
    DFLASH_SEL_RANK, DFLASH_TAP_WIDTH, DFLASH_TOP_K, DFLASH_WINDOW, DflashDrafter, DflashPerf,
    DflashState,
};
use super::doorbell::{CmmBuf, DflashExec, DflashOp, LM_CHUNK_ROWS, LM_CHUNKS};
use super::gguf::{GgufFile, bf16_to_f32};
use super::math::{
    bf16_to_f16_slice, bf16_to_f32_slice, dflash_attend_4h, dflash_attend_tile, dot_bf16_f32,
    dot_f32, f32_to_bf16_slice, flush_range, inval_range, norm_to_bf16, rms_rope_f16, top16_bf16,
};
use super::pool::ThreadPool;
use std::time::Instant;

impl DflashDrafter {
    pub(crate) fn inject_context<E: DflashExec>(
        &mut self,
        engine: &mut E,
        pool: &ThreadPool,
        state: &mut DflashState,
        taps: &[f32],
        start_pos: usize,
        perf: &mut DflashPerf,
    ) -> Result<(), String> {
        let t0 = Instant::now();
        let n_new = taps.len() / DFLASH_TAP_WIDTH;
        if n_new == 0 {
            return Ok(());
        }
        state.truncate(start_pos);
        let (mut cos_t, mut sin_t) = ([[0.0f32; 64]; DFLASH_BLOCK], [[0.0f32; 64]; DFLASH_BLOCK]);
        let mut off = 0usize;
        while off < n_new {
            let chunk = (n_new - off).min(DFLASH_BLOCK);
            let in_addr = self.scratch.in_10240.vir as usize;
            let tap_sl = &taps[off * DFLASH_TAP_WIDTH..(off + chunk) * DFLASH_TAP_WIDTH];
            pool.parallel_n(chunk, |tid, nt| {
                let mut r = tid;
                while r < chunk {
                    let src = &tap_sl[r * DFLASH_TAP_WIDTH..(r + 1) * DFLASH_TAP_WIDTH];
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (in_addr as *mut u16).add(r * DFLASH_TAP_WIDTH),
                            DFLASH_TAP_WIDTH,
                        )
                    };
                    f32_to_bf16_slice(src, dst);
                    unsafe { flush_range(dst.as_ptr().cast::<u8>(), DFLASH_TAP_WIDTH * 2) };
                    r += nt;
                }
            });
            engine.run_overlap(DflashOp::Fc, self.fc.table.phy, || {
                for r in 0..chunk {
                    self.rope_at(start_pos + off + r, &mut cos_t[r], &mut sin_t[r]);
                }
            })?;
            let (raw_a, dst_a, en, eps, inv_n) = (
                self.scratch.out_2048.vir as usize,
                self.scratch.in_2048.vir as usize,
                &self.enc_norm,
                self.eps,
                1.0 / (DFLASH_HIDDEN as f32),
            );
            pool.parallel_n(chunk, |tid, nt| {
                let mut tmp = [0.0f32; DFLASH_HIDDEN];
                let mut r = tid;
                while r < chunk {
                    let src = unsafe {
                        let p = (raw_a as *const u16).add(r * DFLASH_HIDDEN);
                        inval_range(p.cast::<u8>(), DFLASH_HIDDEN * 2);
                        std::slice::from_raw_parts(p, DFLASH_HIDDEN)
                    };
                    bf16_to_f32_slice(src, &mut tmp);
                    let inv = (dot_f32(&tmp, &tmp) * inv_n + eps).sqrt().recip();
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (dst_a as *mut u16).add(r * DFLASH_HIDDEN),
                            DFLASH_HIDDEN,
                        )
                    };
                    norm_to_bf16(&tmp, en, inv, dst);
                    unsafe { flush_range(dst.as_ptr().cast::<u8>(), DFLASH_HIDDEN * 2) };
                    r += nt;
                }
            });

            let append_kv = |l_idx: usize, buf: &CmmBuf, k_norm: &[f32], st: &mut DflashState| {
                let raw_addr = buf.vir as usize;
                let base_pos = st.k_cache[l_idx][0].len() / DFLASH_HEAD_DIM;
                let new_len = (base_pos + chunk) * DFLASH_HEAD_DIM;
                for kh in 0..DFLASH_KV_HEADS {
                    st.k_cache[l_idx][kh].resize(new_len, 0);
                    st.v_cache[l_idx][kh].resize(new_len, 0);
                }
                let kp = [
                    st.k_cache[l_idx][0].as_mut_ptr() as usize,
                    st.k_cache[l_idx][1].as_mut_ptr() as usize,
                ];
                let vp = [
                    st.v_cache[l_idx][0].as_mut_ptr() as usize,
                    st.v_cache[l_idx][1].as_mut_ptr() as usize,
                ];
                pool.parallel_n(chunk * DFLASH_KV_HEADS, |tid, nt| {
                    let mut task = tid;
                    while task < chunk * DFLASH_KV_HEADS {
                        let (r, kh) = (task >> 1, task & 1);
                        let row = unsafe {
                            let p = (raw_addr as *const u16).add(r * 512);
                            inval_range(
                                p.add(kh * DFLASH_HEAD_DIM).cast::<u8>(),
                                DFLASH_HEAD_DIM * 2,
                            );
                            inval_range(
                                p.add(256 + kh * DFLASH_HEAD_DIM).cast::<u8>(),
                                DFLASH_HEAD_DIM * 2,
                            );
                            std::slice::from_raw_parts(p, 512)
                        };
                        let oh = (base_pos + r) * DFLASH_HEAD_DIM;
                        let kd = unsafe {
                            std::slice::from_raw_parts_mut(
                                (kp[kh] as *mut u16).add(oh),
                                DFLASH_HEAD_DIM,
                            )
                        };
                        let vd = unsafe {
                            std::slice::from_raw_parts_mut(
                                (vp[kh] as *mut u16).add(oh),
                                DFLASH_HEAD_DIM,
                            )
                        };
                        rms_rope_f16(
                            &row[kh * DFLASH_HEAD_DIM..(kh + 1) * DFLASH_HEAD_DIM],
                            k_norm,
                            &cos_t[r],
                            &sin_t[r],
                            eps,
                            kd,
                        );
                        bf16_to_f16_slice(
                            &row[256 + kh * DFLASH_HEAD_DIM..256 + (kh + 1) * DFLASH_HEAD_DIM],
                            vd,
                        );
                        task += nt;
                    }
                });
            };

            engine.run_dflash(DflashOp::Proj512, self.layers[0].kv_ctx.table.phy)?;
            for l in 1..DFLASH_LAYERS {
                let prev = l - 1;
                engine.run_overlap(DflashOp::Proj512, self.layers[l].kv_ctx.table.phy, || {
                    append_kv(
                        prev,
                        &self.scratch.out_512[prev & 1],
                        &self.layers[prev].k_norm,
                        state,
                    );
                })?;
            }
            let last = DFLASH_LAYERS - 1;
            append_kv(
                last,
                &self.scratch.out_512[last & 1],
                &self.layers[last].k_norm,
                state,
            );
            off += chunk;
        }
        state.ctx_len = start_pos + n_new;
        perf.ctx_inject_us += t0.elapsed().as_secs_f64() * 1e6;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_block<E: DflashExec>(
        &mut self,
        engine: &mut E,
        pool: &ThreadPool,
        target_gguf: &GgufFile,
        state: &mut DflashState,
        anchor: u32,
        start_pos: usize,
        perf: &mut DflashPerf,
    ) -> Result<[u32; DFLASH_DRAFT_LEN], String> {
        let t_tot = Instant::now();
        let emb_all = target_gguf.tensor_bf16("token_embd.weight")?;
        let mut x = std::mem::take(&mut state.scratch_x);
        let mut h_norm = std::mem::take(&mut state.scratch_h);
        bf16_to_f32_slice(
            &emb_all[anchor as usize * DFLASH_HIDDEN..(anchor as usize + 1) * DFLASH_HIDDEN],
            &mut x[0..DFLASH_HIDDEN],
        );
        bf16_to_f32_slice(
            &emb_all[self.mask_id as usize * DFLASH_HIDDEN
                ..(self.mask_id as usize + 1) * DFLASH_HIDDEN],
            &mut x[DFLASH_HIDDEN..2 * DFLASH_HIDDEN],
        );
        for b in 2..DFLASH_BLOCK {
            x.copy_within(DFLASH_HIDDEN..2 * DFLASH_HIDDEN, b * DFLASH_HIDDEN);
        }
        let (mut cos_t, mut sin_t) = ([[0.0f32; 64]; DFLASH_BLOCK], [[0.0f32; 64]; DFLASH_BLOCK]);
        for b in 0..DFLASH_BLOCK {
            self.rope_at(start_pos + b, &mut cos_t[b], &mut sin_t[b]);
        }
        let scale = (DFLASH_HEAD_DIM as f32).sqrt().recip();

        let t0 = Instant::now();
        Self::rms_pack(
            pool,
            &x,
            &self.layers[0].attn_norm,
            self.eps,
            &mut h_norm,
            &mut self.scratch.in_2048,
        );
        perf.layers_cpu_us += t0.elapsed().as_secs_f64() * 1e6;

        for l in 0..DFLASH_LAYERS {
            let tn = Instant::now();
            engine.run_dflash(DflashOp::Proj512, self.layers[l].attn_conv_proj.table.phy)?;
            perf.layers_npu_us += tn.elapsed().as_secs_f64() * 1e6;

            let tc = Instant::now();
            Self::conv_prep(
                pool,
                &h_norm,
                &self.layers[l].attn_conv_base,
                &self.scratch.out_512[0],
                &mut self.scratch.in_2048,
            );
            perf.layers_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

            let tn = Instant::now();
            engine.run_dflash(DflashOp::Qkv, self.layers[l].qkv.table.phy)?;
            perf.layers_npu_us += tn.elapsed().as_secs_f64() * 1e6;

            let tc = Instant::now();
            self.run_layer_attn(pool, state, l, start_pos, &cos_t, &sin_t, scale);
            perf.layers_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

            let tn = Instant::now();
            engine.run_dflash(DflashOp::Out2048, self.layers[l].attn_out.table.phy)?;
            perf.layers_npu_us += tn.elapsed().as_secs_f64() * 1e6;

            let tc = Instant::now();
            let raw_ca = unsafe {
                std::slice::from_raw_parts(
                    self.scratch.out_512[0].vir as *const u16,
                    DFLASH_BLOCK * 512,
                )
            };
            Self::conv_finish(
                pool,
                &self.scratch.out_2048,
                &self.layers[l].attn_conv_base,
                raw_ca,
                &mut x,
                Some((
                    &self.layers[l].ffn_norm,
                    self.eps,
                    &mut h_norm,
                    &mut self.scratch.in_2048,
                )),
            );
            perf.layers_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

            let tn = Instant::now();
            engine.run_dflash(DflashOp::Proj512, self.layers[l].ffn_conv_proj.table.phy)?;
            perf.layers_npu_us += tn.elapsed().as_secs_f64() * 1e6;

            let tc = Instant::now();
            Self::conv_prep(
                pool,
                &h_norm,
                &self.layers[l].ffn_conv_base,
                &self.scratch.out_512[0],
                &mut self.scratch.in_2048,
            );
            perf.layers_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

            let tn = Instant::now();
            engine.run_dflash(DflashOp::FfnBlock, self.layers[l].ffn_block.phy)?;
            perf.layers_npu_us += tn.elapsed().as_secs_f64() * 1e6;

            let tc = Instant::now();
            let raw_cf = unsafe {
                std::slice::from_raw_parts(
                    self.scratch.out_512[0].vir as *const u16,
                    DFLASH_BLOCK * 512,
                )
            };
            let next_norm = (l + 1 < DFLASH_LAYERS).then(|| {
                (
                    &self.layers[l + 1].attn_norm[..],
                    self.eps,
                    &mut h_norm[..],
                    &mut self.scratch.in_2048,
                )
            });
            Self::conv_finish(
                pool,
                &self.scratch.out_2048,
                &self.layers[l].ffn_conv_base,
                raw_cf,
                &mut x,
                next_norm,
            );
            perf.layers_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
        }

        let draft = self.run_head_selector(engine, pool, state, &x, anchor, perf)?;
        state.scratch_x = x;
        state.scratch_h = h_norm;
        perf.total_draft_us += t_tot.elapsed().as_secs_f64() * 1e6;
        Ok(draft)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_attn(
        &self,
        pool: &ThreadPool,
        state: &DflashState,
        l: usize,
        start_pos: usize,
        cos_t: &[[f32; 64]; DFLASH_BLOCK],
        sin_t: &[[f32; 64]; DFLASH_BLOCK],
        scale: f32,
    ) {
        let qkv_addr = self.scratch.out_2560.vir as usize;
        pool.parallel_n(DFLASH_BLOCK, |tid, nt| {
            let mut b = tid;
            while b < DFLASH_BLOCK {
                unsafe { inval_range((qkv_addr as *const u8).add(b * 2560 * 2), 2560 * 2) };
                b += nt;
            }
        });
        let raw_qkv =
            unsafe { std::slice::from_raw_parts(qkv_addr as *const u16, DFLASH_BLOCK * 2560) };
        let mut blk_k = [[[0u16; DFLASH_HEAD_DIM]; DFLASH_BLOCK]; DFLASH_KV_HEADS];
        let mut blk_v = [[[0u16; DFLASH_HEAD_DIM]; DFLASH_BLOCK]; DFLASH_KV_HEADS];
        let (bk_a, bv_a, kn, eps) = (
            blk_k.as_mut_ptr() as usize,
            blk_v.as_mut_ptr() as usize,
            &self.layers[l].k_norm,
            self.eps,
        );
        pool.parallel_n(DFLASH_BLOCK * DFLASH_KV_HEADS, |tid, nt| {
            let mut task = tid;
            while task < DFLASH_BLOCK * DFLASH_KV_HEADS {
                let (b, kh) = (task >> 1, task & 1);
                let row = &raw_qkv[b * 2560..(b + 1) * 2560];
                let kd = unsafe {
                    &mut (*((bk_a as *mut [[u16; DFLASH_HEAD_DIM]; DFLASH_BLOCK]).add(kh)))[b]
                };
                let vd = unsafe {
                    &mut (*((bv_a as *mut [[u16; DFLASH_HEAD_DIM]; DFLASH_BLOCK]).add(kh)))[b]
                };
                rms_rope_f16(
                    &row[2048 + kh * DFLASH_HEAD_DIM..2048 + (kh + 1) * DFLASH_HEAD_DIM],
                    kn,
                    &cos_t[b],
                    &sin_t[b],
                    eps,
                    kd,
                );
                bf16_to_f16_slice(
                    &row[2304 + kh * DFLASH_HEAD_DIM..2304 + (kh + 1) * DFLASH_HEAD_DIM],
                    vd,
                );
                task += nt;
            }
        });
        let (out_a, qn) = (self.scratch.in_2048.vir as usize, &self.layers[l].q_norm);
        let ctx_k = [&state.k_cache[l][0][..], &state.k_cache[l][1][..]];
        let ctx_v = [&state.v_cache[l][0][..], &state.v_cache[l][1][..]];
        if start_pos + DFLASH_BLOCK <= DFLASH_WINDOW {
            pool.parallel_n(16, |tid, nt| {
                let (mut qt, mut ot) = (
                    [[[0u16; DFLASH_HEAD_DIM]; 4]; 2],
                    [[[0u16; DFLASH_HEAD_DIM]; 4]; 2],
                );
                let mut task = tid;
                while task < 16 {
                    let (rb, rem) = (task >> 3, task & 7);
                    let (kh, hg, r0) = (rem >> 2, rem & 3, rb * 4);
                    let hb = kh * 8 + hg * 2;
                    for dr in 0..4usize {
                        let b = r0 + dr;
                        let row = &raw_qkv[b * 2560..(b + 1) * 2560];
                        for (h, qh) in qt.iter_mut().enumerate() {
                            let head = hb + h;
                            rms_rope_f16(
                                &row[head * DFLASH_HEAD_DIM..(head + 1) * DFLASH_HEAD_DIM],
                                qn,
                                &cos_t[b],
                                &sin_t[b],
                                eps,
                                &mut qh[dr],
                            );
                        }
                    }
                    dflash_attend_tile(
                        &qt, r0, ctx_k[kh], ctx_v[kh], start_pos, &blk_k[kh], &blk_v[kh], scale,
                        &mut ot,
                    );
                    for (dr, (o0, o1)) in ot[0].iter().zip(ot[1].iter()).enumerate() {
                        let b = r0 + dr;
                        unsafe {
                            let pd =
                                (out_a as *mut u16).add(b * DFLASH_HIDDEN + hb * DFLASH_HEAD_DIM);
                            std::ptr::copy_nonoverlapping(o0.as_ptr(), pd, DFLASH_HEAD_DIM);
                            std::ptr::copy_nonoverlapping(
                                o1.as_ptr(),
                                pd.add(DFLASH_HEAD_DIM),
                                DFLASH_HEAD_DIM,
                            );
                            flush_range(pd.cast::<u8>(), 2 * DFLASH_HEAD_DIM * 2);
                        }
                    }
                    task += nt;
                }
            });
        } else {
            pool.parallel_n(DFLASH_BLOCK * DFLASH_KV_HEADS, |tid, nt| {
                let mut qf = [[0u16; DFLASH_HEAD_DIM]; 4];
                let mut task = tid;
                while task < DFLASH_BLOCK * DFLASH_KV_HEADS {
                    let (b, kh) = (task >> 1, task & 1);
                    let row = &raw_qkv[b * 2560..(b + 1) * 2560];
                    let ctx_begin = (start_pos + b + 1)
                        .saturating_sub(DFLASH_WINDOW)
                        .min(start_pos);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_a as *mut u16).add(b * DFLASH_HIDDEN + kh * 1024),
                            1024,
                        )
                    };
                    for sub in 0..2usize {
                        for (g, qg) in qf.iter_mut().enumerate() {
                            let head = kh * 8 + sub * 4 + g;
                            rms_rope_f16(
                                &row[head * DFLASH_HEAD_DIM..(head + 1) * DFLASH_HEAD_DIM],
                                qn,
                                &cos_t[b],
                                &sin_t[b],
                                eps,
                                qg,
                            );
                        }
                        dflash_attend_4h(
                            &qf,
                            ctx_k[kh],
                            ctx_v[kh],
                            ctx_begin,
                            start_pos - ctx_begin,
                            &blk_k[kh],
                            &blk_v[kh],
                            b + 1,
                            scale,
                            &mut dst[sub * 512..(sub + 1) * 512],
                        );
                    }
                    unsafe { flush_range(dst.as_ptr().cast::<u8>(), 1024 * 2) };
                    task += nt;
                }
            });
        }
    }

    fn run_head_selector<E: DflashExec>(
        &mut self,
        engine: &mut E,
        pool: &ThreadPool,
        state: &DflashState,
        x: &[f32],
        anchor: u32,
        perf: &mut DflashPerf,
    ) -> Result<[u32; DFLASH_DRAFT_LEN], String> {
        let t_sel0 = Instant::now();
        let (bf_addr, on, eps, inv_n) = (
            self.scratch.in_2048.vir as usize,
            &self.output_norm,
            self.eps,
            1.0 / (DFLASH_HIDDEN as f32),
        );
        pool.parallel_n(DFLASH_DRAFT_LEN, |tid, nt| {
            let mut s = tid;
            while s < DFLASH_DRAFT_LEN {
                let xb = &x[(s + 1) * DFLASH_HIDDEN..(s + 2) * DFLASH_HIDDEN];
                let inv = (dot_f32(xb, xb) * inv_n + eps).sqrt().recip();
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (bf_addr as *mut u16).add(s * DFLASH_HIDDEN),
                        DFLASH_HIDDEN,
                    )
                };
                norm_to_bf16(xb, on, inv, dst);
                unsafe { flush_range(dst.as_ptr().cast::<u8>(), DFLASH_HIDDEN * 2) };
                s += nt;
            }
        });
        engine.run_dflash(DflashOp::Proj512, self.selector_hidden.table.phy)?;
        perf.selector_us += t_sel0.elapsed().as_secs_f64() * 1e6;

        let t_lm = Instant::now();
        let mut sel_proj = [[0.0f32; DFLASH_SEL_RANK]; DFLASH_DRAFT_LEN];
        let mut top16 = [[(0u32, f32::NEG_INFINITY); DFLASH_TOP_K]; DFLASH_DRAFT_LEN];
        let vocab = self.vocab_size;
        let scan_chunk =
            |c_idx: usize,
             buf: &CmmBuf,
             t16: &mut [[(u32, f32); DFLASH_TOP_K]; DFLASH_DRAFT_LEN]| {
                let row_start = c_idx * LM_CHUNK_ROWS;
                let n_valid = (row_start + LM_CHUNK_ROWS)
                    .min(vocab)
                    .saturating_sub(row_start);
                if n_valid == 0 {
                    return;
                }
                let (ptr, ta) = (buf.vir as usize, t16.as_mut_ptr() as usize);
                pool.parallel_n(DFLASH_DRAFT_LEN, |tid, nt| {
                    let mut s = tid;
                    while s < DFLASH_DRAFT_LEN {
                        let logits = unsafe {
                            let p = (ptr as *const u16).add(s * LM_CHUNK_ROWS);
                            inval_range(p.cast::<u8>(), n_valid * 2);
                            std::slice::from_raw_parts(p, n_valid)
                        };
                        let slot = unsafe { &mut *(ta as *mut [(u32, f32); DFLASH_TOP_K]).add(s) };
                        top16_bf16(logits, row_start, slot);
                        s += nt;
                    }
                });
            };

        let mut active = [0usize; LM_CHUNKS];
        let mut n_act = 0usize;
        for c in 0..LM_CHUNKS {
            if state.active_chunks[c] {
                active[n_act] = c;
                n_act += 1;
            }
        }
        let mut sel_err = Ok(());
        engine.run_overlap(DflashOp::LmHead, self.lm_tables[active[0]][0].phy, || {
            sel_err = self.scratch.out_512[0].inval_fast(DFLASH_DRAFT_LEN * 512 * 2);
            if sel_err.is_ok() {
                let raw = unsafe {
                    std::slice::from_raw_parts(
                        self.scratch.out_512[0].vir as *const u16,
                        DFLASH_DRAFT_LEN * 512,
                    )
                };
                for s in 0..DFLASH_DRAFT_LEN {
                    for r in 0..DFLASH_SEL_RANK {
                        sel_proj[s][r] = bf16_to_f32(raw[s * 512 + r]);
                    }
                }
            }
        })?;
        sel_err?;
        for k in 1..n_act {
            let (prev_c, cur_c) = (active[k - 1], active[k]);
            let prev_buf = &self.scratch.lm_out[(k - 1) & 1];
            engine.run_overlap(DflashOp::LmHead, self.lm_tables[cur_c][k & 1].phy, || {
                scan_chunk(prev_c, prev_buf, &mut top16);
            })?;
        }
        scan_chunk(
            active[n_act - 1],
            &self.scratch.lm_out[(n_act - 1) & 1],
            &mut top16,
        );
        perf.lm_head_us += t_lm.elapsed().as_secs_f64() * 1e6;

        let t_sel1 = Instant::now();
        for slot in &mut top16 {
            slot.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }
        let pred_cb = self.gguf.tensor_bf16("selector_predecessor.weight")?;
        let succ_cb = self.gguf.tensor_bf16("selector_successor.weight")?;
        let (mut draft, mut pred_tok, mut lhs) = (
            [0u32; DFLASH_DRAFT_LEN],
            anchor as usize,
            [0.0f32; DFLASH_SEL_RANK],
        );
        for s in 0..DFLASH_DRAFT_LEN {
            let p_row = &pred_cb[pred_tok * DFLASH_SEL_RANK..(pred_tok + 1) * DFLASH_SEL_RANK];
            for r in 0..DFLASH_SEL_RANK {
                lhs[r] = bf16_to_f32(p_row[r]) * sel_proj[s][r];
            }
            let (mut best_id, mut best_sc) = (top16[s][0].0, f32::NEG_INFINITY);
            for &(cid, unary) in &top16[s] {
                let s_row =
                    &succ_cb[cid as usize * DFLASH_SEL_RANK..(cid as usize + 1) * DFLASH_SEL_RANK];
                let sc = dot_bf16_f32(s_row, &lhs) + unary;
                if sc > best_sc {
                    (best_sc, best_id) = (sc, cid);
                }
            }
            draft[s] = best_id;
            pred_tok = best_id as usize;
        }
        perf.selector_us += t_sel1.elapsed().as_secs_f64() * 1e6;
        Ok(draft)
    }
}
