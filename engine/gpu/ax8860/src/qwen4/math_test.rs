//! NVFP4, RoPE, and DFlash attention parity tests.

use super::gguf::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, fp8_to_f32, unpack_nvfp4};
use super::math::{apply_rope, dflash_attend_tile, rms_rope_bf16};

const FP4_E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn matvec_nvfp4(raw: &[u8], rows: usize, k: usize, gs: f32, x: &[f32], out: &mut [f32]) {
    assert_eq!(k % 64, 0);
    let bpr = k / 64;
    let row_bytes = bpr * 36;
    assert_eq!(raw.len(), rows * row_bytes);
    for r in 0..rows {
        let rraw = &raw[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        for b in 0..bpr {
            let blk = &rraw[b * 36..(b + 1) * 36];
            let qs = &blk[4..36];
            for sb in 0..4 {
                let sc = fp8_to_f32(blk[sb]);
                let xb = b * 64 + sb * 16;
                let mut sub = 0.0f32;
                for j in 0..8 {
                    let byte = qs[sb * 8 + j];
                    sub += x[xb + j] * FP4_E2M1[(byte & 0x0f) as usize];
                    sub += x[xb + 8 + j] * FP4_E2M1[(byte >> 4) as usize];
                }
                acc += sub * sc;
            }
        }
        out[r] = acc * gs;
    }
}

#[test]
fn nvfp4_parity() {
    let mut raw = vec![0u8; 72];
    for blk in 0..2 {
        raw[blk * 36..blk * 36 + 4].copy_from_slice(&[0x38, 0x40, 0x34, 0x3c]);
        for i in 0..32 {
            raw[blk * 36 + 4 + i] = ((blk * 37 + i * 13 + 5) & 0xff) as u8;
        }
    }
    let (mut w_ax, mut s_ax) = (vec![0u8; 64], vec![0u8; 8]);
    unpack_nvfp4(&raw, &mut w_ax, &mut s_ax);
    let x: Vec<f32> = (0..64)
        .map(|i| bf16_to_f32(f32_to_bf16((i as f32 * 0.13).sin())))
        .collect();
    let mut y_ref = [0.0f32; 2];
    matvec_nvfp4(&raw, 2, 64, 0.25, &x, &mut y_ref);
    for r in 0..2 {
        let mut acc = 0.0f32;
        for g in 0..4 {
            let sc = fp8_to_f32(s_ax[r * 4 + g]);
            let mut sub = 0.0f32;
            for j in 0..8 {
                let b = w_ax[r * 32 + g * 8 + j];
                sub += x[g * 16 + 2 * j] * FP4_E2M1[(b & 0xf) as usize];
                sub += x[g * 16 + 2 * j + 1] * FP4_E2M1[(b >> 4) as usize];
            }
            acc += sub * sc;
        }
        assert!((y_ref[r] - acc * 0.25).abs() < 1e-5);
    }

    let (hd, half) = (256usize, 32usize);
    let src: Vec<u16> = (0..hd)
        .map(|i| f32_to_bf16(((i as f32) * 0.13 - 5.0).sin() * 2.5))
        .collect();
    let nw: Vec<f32> = (0..hd).map(|i| 0.8 + 0.003 * i as f32).collect();
    let cos_t: Vec<f32> = (0..half).map(|j| (j as f32 * 0.17 + 0.3).cos()).collect();
    let sin_t: Vec<f32> = (0..half).map(|j| (j as f32 * 0.17 + 0.3).sin()).collect();
    let mut got_r = vec![0u16; hd];
    rms_rope_bf16(&src, &nw, &cos_t, &sin_t, 1e-6, &mut got_r);
    let mut tmp: Vec<f32> = src.iter().map(|&u| bf16_to_f32(u)).collect();
    let inv = (tmp.iter().map(|v| v * v).sum::<f32>() / hd as f32 + 1e-6)
        .sqrt()
        .recip();
    for i in 0..hd {
        tmp[i] *= inv * nw[i];
    }
    apply_rope(&mut tmp, &cos_t, &sin_t);
    for i in 0..hd {
        assert!((bf16_to_f32(f32_to_bf16(tmp[i])) - bf16_to_f32(got_r[i])).abs() <= 1e-3);
    }
}

#[test]
fn attention_parity() {
    let n_ctx = 25usize;
    let mut q_f16 = [[[0u16; 128]; 4]; 2];
    let mut ctx_k = vec![0u16; n_ctx * 128];
    let mut ctx_v = vec![0u16; n_ctx * 128];
    let (mut blk_k, mut blk_v) = ([[0u16; 128]; 8], [[0u16; 128]; 8]);
    for (h, qh) in q_f16.iter_mut().enumerate() {
        for (dr, qr) in qh.iter_mut().enumerate() {
            for (d, qv) in qr.iter_mut().enumerate() {
                *qv = f32_to_f16((((h * 4 + dr) * 13 + d * 7) as f32 * 0.11).sin() * 0.6);
            }
        }
    }
    for t in 0..n_ctx {
        for d in 0..128 {
            ctx_k[t * 128 + d] = f32_to_f16(((t * 17 + d * 5) as f32 * 0.07).cos() * 0.5);
            ctx_v[t * 128 + d] = f32_to_f16(((t * 11 + d * 3) as f32 * 0.09).sin() * 0.8);
        }
    }
    for (dr, qr) in q_f16[0].iter_mut().enumerate() {
        let tt = (dr * 3 + 1).min(n_ctx - 1);
        for (d, qv) in qr.iter_mut().enumerate() {
            let v = if d % 4 == dr { 2.5 } else { -0.2 };
            *qv = f32_to_f16(v);
            ctx_k[tt * 128 + d] = f32_to_f16(v);
            ctx_v[tt * 128 + d] = f32_to_f16(if d % 4 == dr { 1.5 } else { -0.5 });
        }
    }
    for (j, (bk, bv)) in blk_k.iter_mut().zip(blk_v.iter_mut()).enumerate() {
        for d in 0..128 {
            bk[d] = f32_to_f16(((j * 23 + d * 13) as f32 * 0.13).sin() * 0.5);
            bv[d] = f32_to_f16(((j * 19 + d * 7) as f32 * 0.17).cos() * 0.8);
        }
    }
    let scale = 128.0f32.sqrt().recip();
    let mut got_a = [[[0u16; 128]; 4]; 2];
    dflash_attend_tile(
        &q_f16, 4, &ctx_k, &ctx_v, n_ctx, &blk_k, &blk_v, scale, &mut got_a,
    );
    for (h, (qh, gh)) in q_f16.iter().zip(got_a.iter()).enumerate() {
        let _ = h;
        for (dr, (qr, gr)) in qh.iter().zip(gh.iter()).enumerate() {
            let mut sc = Vec::with_capacity(n_ctx + 5 + dr);
            let mut mx = f32::NEG_INFINITY;
            for t in 0..n_ctx {
                let s: f32 = (0..128)
                    .map(|d| f16_to_f32(qr[d]) * f16_to_f32(ctx_k[t * 128 + d]))
                    .sum::<f32>()
                    * scale;
                mx = mx.max(s);
                sc.push(s);
            }
            for bk in blk_k.iter().take(5 + dr) {
                let s: f32 = (0..128)
                    .map(|d| f16_to_f32(qr[d]) * f16_to_f32(bk[d]))
                    .sum::<f32>()
                    * scale;
                mx = mx.max(s);
                sc.push(s);
            }
            let sum: f32 = sc
                .iter_mut()
                .map(|v| {
                    *v = (*v - mx).exp();
                    *v
                })
                .sum();
            let mut o = [0.0f32; 128];
            for (t, &sv) in sc.iter().enumerate().take(n_ctx) {
                let w = sv / sum;
                for d in 0..128 {
                    o[d] += w * f16_to_f32(ctx_v[t * 128 + d]);
                }
            }
            for (j, bv) in blk_v.iter().enumerate().take(5 + dr) {
                let w = sc[n_ctx + j] / sum;
                for d in 0..128 {
                    o[d] += w * f16_to_f32(bv[d]);
                }
            }
            for (od, &gd) in o.iter().zip(gr.iter()) {
                assert!((od - bf16_to_f32(gd)).abs() < 5e-3);
            }
        }
    }
}
