use crate::mtp::*;
use crate::ops::{apply_rope_interleaved, rms_norm_f32};
use crate::turbo_test::{
    bytes_to_bf16_f32, f32_to_bytes, mxfp8_cpu_ref, sim_run_single, u16_to_bytes,
};
use ax_sim::exec::{Chip, Kernel as SimKernel, Memory};
use ax_tinyc::asm::write_axmodel;
use tessera_ax8860::qwen4::doorbell::parse_resident;
use tessera_ax8860::qwen4::gguf::pack_f32_mxfp8;
use tessera_ax8860::qwen4::gguf::{bf16_to_f32, f32_to_bf16, fp8_to_f32, pack_f32_nvfp4};
use tessera_ax8860::qwen4::math::silu;
use tessera_ax8860::qwen4::pool::ThreadPool;

#[test]
fn sim_split_experts() {
    let mut counts = [0usize; 4];
    for e in 0..385usize {
        let mut covered = [false; 18];
        for (r, cnt) in counts.iter_mut().enumerate() {
            let sl = tp4_expert_slices(e, r, 4, 2304);
            assert!(sl.len() == 4 || sl.len() == 5);
            *cnt += sl.len();
            for s in sl {
                assert!(!covered[s]);
                covered[s] = true;
            }
        }
        assert!(covered.iter().all(|&c| c));
    }
    assert!(counts.iter().max().unwrap() - counts.iter().min().unwrap() <= 1);
    assert_eq!(
        dspark_verify_greedy(&[10, 20, 30, 40, 50], &[10, 20, 99, 40, 50, 60]),
        (2, vec![10, 20, 99], 99)
    );
    assert_eq!(
        dspark_verify_greedy(&[10, 20, 30], &[10, 20, 30, 40]),
        (3, vec![10, 20, 30, 40], 40)
    );

    let (hidden_e, slices_e) = (1024usize, 8usize);
    for batch_e in [6usize, 8usize] {
        let mut rng_s = 0x1234_5678_9abc_def0u64 ^ (batch_e as u64);
        let mut next_f = || -> f32 {
            rng_s = rng_s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((rng_s >> 33) as f32) / ((1u64 << 31) as f32)) * 2.0 - 1.0
        };
        let x_e: Vec<u16> = (0..batch_e * hidden_e)
            .map(|_| f32_to_bf16(next_f() * 0.5))
            .collect();
        let mut scales_e = vec![0.0f32; slices_e * 16];
        let mut factors_e = vec![0.0f32; slices_e * batch_e * 8];
        let mut want_e = vec![0.0f32; batch_e * hidden_e];
        let nvfp4_lut = [
            0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
            -6.0,
        ];
        let deq_nv = |w: &[u8], s: &[u8], rows: usize, cols: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; rows * cols];
            let gs = cols / 16;
            for r in 0..rows {
                for k in 0..cols {
                    let b = w[r * (cols / 2) + k / 2];
                    let nib = if k % 2 == 0 { b & 0xf } else { b >> 4 } as usize;
                    out[r * cols + k] = nvfp4_lut[nib] * fp8_to_f32(s[r * gs + k / 16]);
                }
            }
            out
        };
        let mut per_slice = Vec::with_capacity(slices_e);
        for sl in 0..slices_e {
            let sg = 0.08 + 0.02 * (sl as f32);
            let su = 0.07 + 0.02 * (sl as f32);
            scales_e[sl * 16..sl * 16 + 8].fill(sg);
            scales_e[sl * 16 + 8..sl * 16 + 16].fill(su);
            for b in 0..batch_e {
                let fv = if (sl + b) % 3 == 0 {
                    0.0
                } else {
                    0.3 + 0.1 * b as f32
                };
                let fb = (sl * batch_e + b) * 8;
                factors_e[fb..fb + 8].fill(fv);
            }
            let gu_mat: Vec<f32> = (0..256 * hidden_e).map(|_| next_f() * 1.2).collect();
            let mut gu_w = vec![0u8; 256 * (hidden_e / 2)];
            let mut gu_s_raw = vec![0u8; 256 * (hidden_e / 16)];
            pack_f32_nvfp4(
                &gu_mat,
                256,
                hidden_e,
                256,
                hidden_e,
                1.0,
                &mut gu_w,
                &mut gu_s_raw,
            );
            let mut gu_s = vec![0u8; gu_s_raw.len()];
            order_nvfp4_scales(&gu_s_raw, 256, hidden_e / 16, &mut gu_s);

            let dn_mat: Vec<f32> = (0..hidden_e * 128).map(|_| next_f() * 0.9).collect();
            let mut dn_w = vec![0u8; hidden_e * 64];
            let mut dn_s_pad = vec![0u8; hidden_e * 32];
            pack_f32_nvfp4(
                &dn_mat,
                hidden_e,
                128,
                hidden_e,
                128,
                1.0,
                &mut dn_w,
                &mut dn_s_pad,
            );
            let mut dn_s_raw = vec![0u8; hidden_e * 8];
            for r in 0..hidden_e {
                dn_s_raw[r * 8..(r + 1) * 8].copy_from_slice(&dn_s_pad[r * 32..r * 32 + 8]);
            }
            let mut dn_s = vec![0u8; dn_s_raw.len()];
            order_nvfp4_scales(&dn_s_raw, hidden_e, 8, &mut dn_s);

            let gu_f = deq_nv(&gu_w, &gu_s_raw, 256, hidden_e);
            let dn_f = deq_nv(&dn_w, &dn_s_raw, hidden_e, 128);
            for b in 0..batch_e {
                let mut h_sl = [0.0f32; 128];
                let fac = factors_e[(sl * batch_e + b) * 8];
                for o in 0..128 {
                    let (mut ga, mut ua) = (0.0f32, 0.0f32);
                    for k in 0..hidden_e {
                        let xv = bf16_to_f32(x_e[b * hidden_e + k]);
                        ga += xv * gu_f[o * hidden_e + k];
                        ua += xv * gu_f[(128 + o) * hidden_e + k];
                    }
                    h_sl[o] = silu((ga * sg).min(10.0)) * (ua * su).clamp(-10.0, 10.0) * fac;
                }
                for r in 0..hidden_e {
                    let mut acc = 0.0f32;
                    for o in 0..128 {
                        acc += h_sl[o] * dn_f[r * 128 + o];
                    }
                    want_e[b * hidden_e + r] += acc;
                }
            }
            per_slice.push((gu_w, gu_s, dn_w, dn_s));
        }

        let parsed = parse_resident(
            &tessera_ax8860_kernels::read_kernel("split_experts_nvfp4.kernel").unwrap(),
        )
        .unwrap();
        let pb_s = format!("batch={batch_e}");
        let module = parsed
            .module(&[
                "n_cores=4",
                pb_s.as_str(),
                "slices=8",
                "hidden=1024",
                "joined=2",
                "rounds=0",
            ])
            .unwrap();
        let axm = write_axmodel(&module).unwrap();
        let kern = SimKernel::from_axmodel(&axm).unwrap();
        let mut mem = Memory::new();
        let alloc_wr = |mem: &mut Memory, bytes: &[u8]| -> u64 {
            let (a, _) = mem.alloc(bytes.len().max(64) as u64, 64, false).unwrap();
            mem.write(a, bytes).unwrap();
            a
        };
        let zero_off = alloc_wr(&mut mem, &[0u8; 64]);
        let mut in_addrs = Vec::new();
        in_addrs.push(alloc_wr(
            &mut mem,
            &x_e.iter().flat_map(|u| u.to_le_bytes()).collect::<Vec<_>>(),
        ));
        in_addrs.push(alloc_wr(
            &mut mem,
            &scales_e
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ));
        in_addrs.push(alloc_wr(
            &mut mem,
            &factors_e
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ));
        for (gw, gs, dw, ds) in &per_slice {
            in_addrs.push(alloc_wr(&mut mem, gw));
            in_addrs.push(alloc_wr(&mut mem, gs));
            in_addrs.push(alloc_wr(&mut mem, dw));
            in_addrs.push(alloc_wr(&mut mem, ds));
        }
        let (a_y, _) = mem
            .alloc((batch_e * hidden_e * 2) as u64, 64, false)
            .unwrap();
        let (a_cs, _) = mem
            .alloc((4 * batch_e * hidden_e * 2) as u64, 64, false)
            .unwrap();
        let mut args = Vec::new();
        let mut cur = 0usize;
        for reg in kern.inputs() {
            if reg.name.ends_with("_offset") {
                args.push(zero_off);
            } else {
                args.push(in_addrs[cur]);
                cur += 1;
            }
        }
        args.push(a_y);
        args.push(a_cs);
        Chip::default().run(&kern, &args, &mut mem).unwrap();
        let mut raw = vec![0u8; batch_e * hidden_e * 2];
        mem.read(a_y, &mut raw).unwrap();
        let (mut se, mut sw) = (0.0f64, 0.0f64);
        for (i, &w) in want_e.iter().enumerate() {
            let g = bf16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
            se += ((g - w) as f64).powi(2);
            sw += (w as f64).powi(2);
        }
        let rel = (se / sw.max(1e-12)).sqrt();
        assert!(sw > 1.0, "split_experts_nvfp4 B={batch_e} zero ref");
        assert!(rel < 0.015, "split_experts_nvfp4 B={batch_e} rel_rms={rel}");
    }
}

/// Sparse MLA attention over SWA ring + compressed KV with `attn_sink`.
#[allow(clippy::too_many_arguments)]
fn sparse_attn_heads(
    pool: &ThreadPool,
    q: &[f32],
    n_heads: usize,
    head_dim: usize,
    win_kv: &[u16],
    win_idxs: &[usize],
    comp_kv: &[u16],
    comp_idxs: &[usize],
    attn_sink: &[f32],
    scale: f32,
    out: &mut [f32],
) {
    let q_ptr = q.as_ptr() as usize;
    let wkv_ptr = win_kv.as_ptr() as usize;
    let ckv_ptr = comp_kv.as_ptr() as usize;
    let out_ptr = out.as_mut_ptr() as usize;
    let n_w = win_idxs.len();
    let n_c = comp_idxs.len();
    let tot = n_w + n_c;
    pool.parallel(|tid, nt| {
        let mut scores = vec![0.0f32; tot];
        for h in (tid..n_heads).step_by(nt) {
            let qh = unsafe {
                std::slice::from_raw_parts((q_ptr as *const f32).add(h * head_dim), head_dim)
            };
            let oh = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(h * head_dim), head_dim)
            };
            let mut mx = -1.0e30f32;
            for (i, &slot) in win_idxs.iter().enumerate() {
                let kv = unsafe {
                    std::slice::from_raw_parts(
                        (wkv_ptr as *const u16).add(slot * head_dim),
                        head_dim,
                    )
                };
                let s = dot_f32_bf16(qh, kv) * scale;
                scores[i] = s;
                mx = mx.max(s);
            }
            for (i, &slot) in comp_idxs.iter().enumerate() {
                let kv = unsafe {
                    std::slice::from_raw_parts(
                        (ckv_ptr as *const u16).add(slot * head_dim),
                        head_dim,
                    )
                };
                let s = dot_f32_bf16(qh, kv) * scale;
                scores[n_w + i] = s;
                mx = mx.max(s);
            }
            let mx = mx.max(attn_sink[h]);
            let mut sum_exp = (attn_sink[h] - mx).exp();
            for s in &mut scores {
                let e = (*s - mx).exp();
                *s = e;
                sum_exp += e;
            }
            let inv = sum_exp.recip();
            oh.fill(0.0);
            for (i, &slot) in win_idxs.iter().enumerate() {
                let w = scores[i] * inv;
                let kv = unsafe {
                    std::slice::from_raw_parts(
                        (wkv_ptr as *const u16).add(slot * head_dim),
                        head_dim,
                    )
                };
                tessera_ax8860::qwen4::math::axpy_bf16(oh, kv, w);
            }
            for (i, &slot) in comp_idxs.iter().enumerate() {
                let w = scores[n_w + i] * inv;
                let kv = unsafe {
                    std::slice::from_raw_parts(
                        (ckv_ptr as *const u16).add(slot * head_dim),
                        head_dim,
                    )
                };
                tessera_ax8860::qwen4::math::axpy_bf16(oh, kv, w);
            }
        }
    });
}

#[inline]
fn dot_f32_bf16(a: &[f32], b: &[u16]) -> f32 {
    tessera_ax8860::qwen4::math::dot_bf16_f32(b, a)
}

#[test]
fn sim_attn_io() {
    // 1. ds41_attention_in: wq_a + q_norm + wq_b + RoPE + wkv + kv_norm + RoPE.
    let (batch, inputs, qr, qpad, heads, width, rd) = (
        1usize, 512usize, 512usize, 512usize, 4usize, 512usize, 64usize,
    );
    let eps = 1e-12f32;
    let mut rng_s = 0x1234_5678_9abc_def0u64;
    let mut next_f = || -> f32 {
        rng_s = rng_s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((rng_s >> 33) as f32) / ((1u64 << 31) as f32)) * 2.0 - 1.0
    };
    let x_bf16: Vec<u16> = (0..batch * inputs)
        .map(|_| f32_to_bf16(next_f() * 0.5))
        .collect();
    let mut mk_mxfp8 = |rows: usize, cols: usize| -> (Vec<u8>, Vec<u8>) {
        let mat: Vec<f32> = (0..rows * cols).map(|_| next_f() * 0.4).collect();
        let mut w = vec![0u8; rows * cols];
        let mut s = vec![0u8; rows * (cols / 16)];
        pack_f32_mxfp8(&mat, rows, cols, rows, cols, &mut w, &mut s);
        (w, s)
    };
    let (wa, sa) = mk_mxfp8(qr, inputs);
    let (wk, sk) = mk_mxfp8(width, inputs);
    let (wb, sb) = mk_mxfp8(heads * width, qr);
    let qn: Vec<f32> = (0..qr)
        .map(|i| 0.7 + 0.3 * ((i as f32) * 0.04).sin())
        .collect();
    let kn: Vec<f32> = (0..width)
        .map(|i| 0.8 + 0.2 * ((i as f32) * 0.05).cos())
        .collect();
    let (mut cos_b, mut sinf_b, mut sini_b) =
        (vec![0.0f32; rd], vec![0.0f32; rd], vec![0.0f32; rd]);
    let (mut cos_h, mut sin_h) = (vec![0.0f32; rd / 2], vec![0.0f32; rd / 2]);
    for j in 0..rd / 2 {
        let th = (j as f32 + 1.0) * 0.17;
        cos_h[j] = th.cos();
        sin_h[j] = th.sin();
        cos_b[2 * j] = cos_h[j];
        cos_b[2 * j + 1] = cos_h[j];
        sinf_b[2 * j] = -sin_h[j];
        sinf_b[2 * j + 1] = sin_h[j];
        sini_b[2 * j] = sin_h[j];
        sini_b[2 * j + 1] = -sin_h[j];
    }
    let mut swap = vec![0u16; 128 * rd];
    for r in 0..rd {
        swap[r * rd + (r ^ 1)] = f32_to_bf16(1.0);
    }

    let in_defs = [
        "n_cores=4",
        "batch=1",
        "inputs=512",
        "rank_of_query=512",
        "q_rank_pad=512",
        "heads=4",
        "width=512",
        "rotary=64",
    ];
    let outs = sim_run_single(
        &tessera_ax8860_kernels::read_kernel("ds41_attention_in.kernel").unwrap(),
        &in_defs,
        &[
            &u16_to_bytes(&x_bf16),
            &wa,
            &sa,
            &wk,
            &sk,
            &f32_to_bytes(&qn),
            &f32_to_bytes(&kn),
            &wb,
            &sb,
            &f32_to_bytes(&cos_b),
            &f32_to_bytes(&sinf_b),
            &u16_to_bytes(&swap),
        ],
        &[heads * width * 2, width * 2, qpad * 2, qr * 2, width * 2],
        None,
    );
    let got_q = bytes_to_bf16_f32(&outs[0]);
    let got_kv = bytes_to_bf16_f32(&outs[1]);
    let got_qn = bytes_to_bf16_f32(&outs[2]);

    let qa_raw = mxfp8_cpu_ref(&x_bf16, &wa, &sa, 1, inputs, qr);
    let mut want_qn = vec![0.0f32; qr];
    rms_norm_f32(&qa_raw, &qn, eps, &mut want_qn);
    let qn_bf16: Vec<u16> = want_qn.iter().map(|&v| f32_to_bf16(v)).collect();
    let mut want_q = mxfp8_cpu_ref(&qn_bf16, &wb, &sb, 1, qr, heads * width);
    for h in 0..heads {
        apply_rope_interleaved(
            &mut want_q[h * width + width - rd..(h + 1) * width],
            &cos_h,
            &sin_h,
            false,
        );
    }
    let kv_raw = mxfp8_cpu_ref(&x_bf16, &wk, &sk, 1, inputs, width);
    let mut want_kv = vec![0.0f32; width];
    rms_norm_f32(&kv_raw, &kn, eps, &mut want_kv);
    apply_rope_interleaved(&mut want_kv[width - rd..width], &cos_h, &sin_h, false);

    for (tag, got, want) in [
        ("qn", &got_qn, &want_qn),
        ("q", &got_q, &want_q),
        ("kv", &got_kv, &want_kv),
    ] {
        let mut sq_e = 0.0f64;
        let mut sq_w = 0.0f64;
        for (&g, &w) in got.iter().zip(want.iter()) {
            sq_e += ((g - w) as f64).powi(2);
            sq_w += (w as f64).powi(2);
        }
        let rel = (sq_e / sq_w.max(1e-12)).sqrt();
        assert!(rel < 0.01, "attention_in {tag} rel_rms={rel}");
    }

    // 2. ds41_attention_out (rounds=0, groups=2, cores=4): inv_rope + grouped wo_a + wo_b.
    let (groups, o_rank, outputs) = (2usize, 256usize, 512usize);
    let grp_in = (heads / groups) * width;
    let middles = groups * o_rank;
    let (wo_a, so_a) = mk_mxfp8(middles, grp_in);
    let (wo_b, so_b) = mk_mxfp8(outputs, middles);
    let o_in_bf16: Vec<u16> = (0..heads * width)
        .map(|_| f32_to_bf16(next_f() * 0.5))
        .collect();
    let out_defs = [
        "n_cores=4",
        "batch=1",
        "heads=4",
        "width=512",
        "rotary=64",
        "groups=2",
        "rank_of_group=256",
        "outputs=512",
        "rounds=0",
    ];
    let ao = sim_run_single(
        &tessera_ax8860_kernels::read_kernel("ds41_attention_out.kernel").unwrap(),
        &out_defs,
        &[
            &u16_to_bytes(&o_in_bf16),
            &f32_to_bytes(&cos_b),
            &f32_to_bytes(&sini_b),
            &u16_to_bytes(&swap),
            &wo_a,
            &so_a,
            &wo_b,
            &so_b,
        ],
        &[outputs * 2, middles * 2],
        None,
    );
    let got_out = bytes_to_bf16_f32(&ao[0]);
    let mut z: Vec<f32> = o_in_bf16.iter().map(|&u| bf16_to_f32(u)).collect();
    for h in 0..heads {
        apply_rope_interleaved(
            &mut z[h * width + width - rd..(h + 1) * width],
            &cos_h,
            &sin_h,
            true,
        );
    }
    let z_bf16: Vec<u16> = z.iter().map(|&v| f32_to_bf16(v)).collect();
    let mut mid_f = Vec::with_capacity(middles);
    for g in 0..groups {
        let m_g = mxfp8_cpu_ref(
            &z_bf16[g * grp_in..(g + 1) * grp_in],
            &wo_a[g * o_rank * grp_in..(g + 1) * o_rank * grp_in],
            &so_a[g * o_rank * (grp_in / 16)..(g + 1) * o_rank * (grp_in / 16)],
            1,
            grp_in,
            o_rank,
        );
        mid_f.extend_from_slice(&m_g);
    }
    let mid_bf16: Vec<u16> = mid_f.iter().map(|&v| f32_to_bf16(v)).collect();
    let want_out = mxfp8_cpu_ref(&mid_bf16, &wo_b, &so_b, 1, middles, outputs);
    let (mut sq_e, mut sq_w) = (0.0f64, 0.0f64);
    for (&g, &w) in got_out.iter().zip(want_out.iter()) {
        sq_e += ((g - w) as f64).powi(2);
        sq_w += (w as f64).powi(2);
    }
    let rel = (sq_e / sq_w.max(1e-12)).sqrt();
    assert!(rel < 0.02, "attention_out rel_rms={rel}");

    // 3. selected_attention_bf16: partial window + partial selected + sink + mask.
    let (win, sel, tot) = (512usize, 512usize, 512usize);
    let n_win = 17usize;
    let n_sel = 11usize;
    let q_att: Vec<u16> = (0..heads * width)
        .map(|i| f32_to_bf16(((i as f32) * 0.037).sin() * 0.8))
        .collect();
    let mut recent = vec![0u16; win * width];
    for t in 0..n_win {
        for d in 0..width {
            recent[t * width + d] = f32_to_bf16((((t * 17 + d) as f32) * 0.019).cos() * 0.6);
        }
    }
    let mut older = vec![0u16; tot * width];
    for t in 0..tot {
        for d in 0..width {
            older[t * width + d] = f32_to_bf16((((t * 31 + d) as f32) * 0.013).sin() * 0.6);
        }
    }
    let mut order = vec![0i32; sel];
    let sel_idxs: Vec<usize> = (0..n_sel).map(|i| (i * 37 + 5) % tot).collect();
    for (i, &idx) in sel_idxs.iter().enumerate() {
        order[i] = idx as i32;
    }
    let mut mask = vec![-1.0e30f32; win + sel];
    mask[..n_win].fill(0.0);
    mask[win..win + n_sel].fill(0.0);
    let sink: Vec<f32> = (0..heads).map(|h| 0.5 + 0.3 * h as f32).collect();
    let scale = (width as f32).sqrt().recip();
    let att_defs = [
        "n_cores=4",
        "batch=1",
        "heads=4",
        "width=512",
        "window=512",
        "selected=512",
        "total=512",
    ];
    let ord_bytes: Vec<u8> = order.iter().flat_map(|x| x.to_le_bytes()).collect();
    let at_outs = sim_run_single(
        &tessera_ax8860_kernels::read_kernel("selected_attention_bf16.kernel").unwrap(),
        &att_defs,
        &[
            &u16_to_bytes(&q_att),
            &u16_to_bytes(&recent),
            &u16_to_bytes(&older),
            &ord_bytes,
            &f32_to_bytes(&mask),
            &f32_to_bytes(&sink),
            &f32_to_bytes(&[scale]),
        ],
        &[
            heads * width * 2,
            4 * heads * width * 4,
            4 * heads * 4,
            4 * heads * 4,
        ],
        None,
    );
    let got_att = bytes_to_bf16_f32(&at_outs[0]);
    let q_att_f: Vec<f32> = q_att.iter().map(|&u| bf16_to_f32(u)).collect();
    let win_idxs: Vec<usize> = (0..n_win).collect();
    let mut want_att = vec![0.0f32; heads * width];
    let pool = ThreadPool::new(1);
    sparse_attn_heads(
        &pool,
        &q_att_f,
        heads,
        width,
        &recent,
        &win_idxs,
        &older,
        &sel_idxs,
        &sink,
        scale,
        &mut want_att,
    );
    let (mut sq_e, mut sq_w) = (0.0f64, 0.0f64);
    for (&g, &w) in got_att.iter().zip(want_att.iter()) {
        sq_e += ((g - w) as f64).powi(2);
        sq_w += (w as f64).powi(2);
    }
    let rel = (sq_e / sq_w.max(1e-12)).sqrt();
    assert!(rel < 0.01, "selected_attention rel_rms={rel}");
}
