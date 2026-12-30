//! AArch64 ASIMDHP attention kernels for QSA and DFlash2.

#![cfg(target_arch = "aarch64")]

use super::neon::{f32_to_f16_hw, f32x4_to_bf16, softmax_row};
use core::arch::aarch64::*;
use std::mem::MaybeUninit;

#[target_feature(enable = "fp16")]
unsafe fn hsum_f16x8(acc: uint16x8_t) -> f32 {
    unsafe {
        let (lo, hi): (float32x4_t, float32x4_t);
        core::arch::asm!(
            "fcvtl {lo:v}.4s, {a:v}.4h",
            "fcvtl2 {hi:v}.4s, {a:v}.8h",
            a = in(vreg) acc, lo = out(vreg) lo, hi = out(vreg) hi,
            options(pure, nomem, nostack, preserves_flags),
        );
        vaddvq_f32(vaddq_f32(lo, hi))
    }
}

#[target_feature(enable = "fp16")]
unsafe fn dot_4q_k<const HD: usize>(q: &[[u16; HD]; 4], k: &[u16]) -> [f32; 4] {
    unsafe {
        let (pk, pq0, pq1, pq2, pq3) = (
            k.as_ptr(),
            q[0].as_ptr(),
            q[1].as_ptr(),
            q[2].as_ptr(),
            q[3].as_ptr(),
        );
        let (mut a0, mut a1, mut a2, mut a3) = (
            vdupq_n_u16(0),
            vdupq_n_u16(0),
            vdupq_n_u16(0),
            vdupq_n_u16(0),
        );
        let mut d = 0usize;
        while d < HD {
            let (k0, k1) = (vld1q_u16(pk.add(d)), vld1q_u16(pk.add(d + 8)));
            let (q00, q01) = (vld1q_u16(pq0.add(d)), vld1q_u16(pq0.add(d + 8)));
            let (q10, q11) = (vld1q_u16(pq1.add(d)), vld1q_u16(pq1.add(d + 8)));
            let (q20, q21) = (vld1q_u16(pq2.add(d)), vld1q_u16(pq2.add(d + 8)));
            let (q30, q31) = (vld1q_u16(pq3.add(d)), vld1q_u16(pq3.add(d + 8)));
            core::arch::asm!(
                "fmla {a0:v}.8h, {k0:v}.8h, {q00:v}.8h", "fmla {a1:v}.8h, {k0:v}.8h, {q10:v}.8h",
                "fmla {a2:v}.8h, {k0:v}.8h, {q20:v}.8h", "fmla {a3:v}.8h, {k0:v}.8h, {q30:v}.8h",
                "fmla {a0:v}.8h, {k1:v}.8h, {q01:v}.8h", "fmla {a1:v}.8h, {k1:v}.8h, {q11:v}.8h",
                "fmla {a2:v}.8h, {k1:v}.8h, {q21:v}.8h", "fmla {a3:v}.8h, {k1:v}.8h, {q31:v}.8h",
                a0 = inout(vreg) a0, a1 = inout(vreg) a1, a2 = inout(vreg) a2, a3 = inout(vreg) a3,
                k0 = in(vreg) k0, k1 = in(vreg) k1,
                q00 = in(vreg) q00, q01 = in(vreg) q01, q10 = in(vreg) q10, q11 = in(vreg) q11,
                q20 = in(vreg) q20, q21 = in(vreg) q21, q30 = in(vreg) q30, q31 = in(vreg) q31,
                options(pure, nomem, nostack, preserves_flags),
            );
            d += 16;
        }
        [
            hsum_f16x8(a0),
            hsum_f16x8(a1),
            hsum_f16x8(a2),
            hsum_f16x8(a3),
        ]
    }
}

#[target_feature(enable = "fp16")]
unsafe fn dot_4q_4k<const HD: usize>(q: &[[u16; HD]; 4], ks: [*const u16; 4]) -> [[f32; 4]; 4] {
    unsafe {
        let (pq0, pq1, pq2, pq3) = (q[0].as_ptr(), q[1].as_ptr(), q[2].as_ptr(), q[3].as_ptr());
        let (mut c00, mut c01, mut c02, mut c03) = (
            vdupq_n_u16(0),
            vdupq_n_u16(0),
            vdupq_n_u16(0),
            vdupq_n_u16(0),
        );
        let (mut c10, mut c11, mut c12, mut c13) = (
            vdupq_n_u16(0),
            vdupq_n_u16(0),
            vdupq_n_u16(0),
            vdupq_n_u16(0),
        );
        let (mut c20, mut c21, mut c22, mut c23) = (
            vdupq_n_u16(0),
            vdupq_n_u16(0),
            vdupq_n_u16(0),
            vdupq_n_u16(0),
        );
        let (mut c30, mut c31, mut c32, mut c33) = (
            vdupq_n_u16(0),
            vdupq_n_u16(0),
            vdupq_n_u16(0),
            vdupq_n_u16(0),
        );
        let mut d = 0usize;
        while d < HD {
            let (vq0, vq1, vq2, vq3) = (
                vld1q_u16(pq0.add(d)),
                vld1q_u16(pq1.add(d)),
                vld1q_u16(pq2.add(d)),
                vld1q_u16(pq3.add(d)),
            );
            let (vk0, vk1, vk2, vk3) = (
                vld1q_u16(ks[0].add(d)),
                vld1q_u16(ks[1].add(d)),
                vld1q_u16(ks[2].add(d)),
                vld1q_u16(ks[3].add(d)),
            );
            core::arch::asm!(
                "fmla {c00:v}.8h, {vk0:v}.8h, {vq0:v}.8h", "fmla {c01:v}.8h, {vk0:v}.8h, {vq1:v}.8h",
                "fmla {c02:v}.8h, {vk0:v}.8h, {vq2:v}.8h", "fmla {c03:v}.8h, {vk0:v}.8h, {vq3:v}.8h",
                "fmla {c10:v}.8h, {vk1:v}.8h, {vq0:v}.8h", "fmla {c11:v}.8h, {vk1:v}.8h, {vq1:v}.8h",
                "fmla {c12:v}.8h, {vk1:v}.8h, {vq2:v}.8h", "fmla {c13:v}.8h, {vk1:v}.8h, {vq3:v}.8h",
                "fmla {c20:v}.8h, {vk2:v}.8h, {vq0:v}.8h", "fmla {c21:v}.8h, {vk2:v}.8h, {vq1:v}.8h",
                "fmla {c22:v}.8h, {vk2:v}.8h, {vq2:v}.8h", "fmla {c23:v}.8h, {vk2:v}.8h, {vq3:v}.8h",
                "fmla {c30:v}.8h, {vk3:v}.8h, {vq0:v}.8h", "fmla {c31:v}.8h, {vk3:v}.8h, {vq1:v}.8h",
                "fmla {c32:v}.8h, {vk3:v}.8h, {vq2:v}.8h", "fmla {c33:v}.8h, {vk3:v}.8h, {vq3:v}.8h",
                c00 = inout(vreg) c00, c01 = inout(vreg) c01, c02 = inout(vreg) c02, c03 = inout(vreg) c03,
                c10 = inout(vreg) c10, c11 = inout(vreg) c11, c12 = inout(vreg) c12, c13 = inout(vreg) c13,
                c20 = inout(vreg) c20, c21 = inout(vreg) c21, c22 = inout(vreg) c22, c23 = inout(vreg) c23,
                c30 = inout(vreg) c30, c31 = inout(vreg) c31, c32 = inout(vreg) c32, c33 = inout(vreg) c33,
                vq0 = in(vreg) vq0, vq1 = in(vreg) vq1, vq2 = in(vreg) vq2, vq3 = in(vreg) vq3,
                vk0 = in(vreg) vk0, vk1 = in(vreg) vk1, vk2 = in(vreg) vk2, vk3 = in(vreg) vk3,
                options(pure, nomem, nostack, preserves_flags),
            );
            d += 8;
        }
        [
            [
                hsum_f16x8(c00),
                hsum_f16x8(c01),
                hsum_f16x8(c02),
                hsum_f16x8(c03),
            ],
            [
                hsum_f16x8(c10),
                hsum_f16x8(c11),
                hsum_f16x8(c12),
                hsum_f16x8(c13),
            ],
            [
                hsum_f16x8(c20),
                hsum_f16x8(c21),
                hsum_f16x8(c22),
                hsum_f16x8(c23),
            ],
            [
                hsum_f16x8(c30),
                hsum_f16x8(c31),
                hsum_f16x8(c32),
                hsum_f16x8(c33),
            ],
        ]
    }
}

#[target_feature(enable = "fp16")]
unsafe fn axpy_4out_v<const HD: usize>(out: &mut [[u16; HD]; 4], v: &[u16], w: [u16; 4]) {
    unsafe {
        let (pv, po0, po1, po2, po3) = (
            v.as_ptr(),
            out[0].as_mut_ptr(),
            out[1].as_mut_ptr(),
            out[2].as_mut_ptr(),
            out[3].as_mut_ptr(),
        );
        let (w0, w1, w2, w3) = (
            vdupq_n_u16(w[0]),
            vdupq_n_u16(w[1]),
            vdupq_n_u16(w[2]),
            vdupq_n_u16(w[3]),
        );
        let mut d = 0usize;
        while d < HD {
            let vt = vld1q_u16(pv.add(d));
            let (mut o0, mut o1, mut o2, mut o3) = (
                vld1q_u16(po0.add(d)),
                vld1q_u16(po1.add(d)),
                vld1q_u16(po2.add(d)),
                vld1q_u16(po3.add(d)),
            );
            core::arch::asm!(
                "fmla {o0:v}.8h, {vt:v}.8h, {w0:v}.8h", "fmla {o1:v}.8h, {vt:v}.8h, {w1:v}.8h",
                "fmla {o2:v}.8h, {vt:v}.8h, {w2:v}.8h", "fmla {o3:v}.8h, {vt:v}.8h, {w3:v}.8h",
                o0 = inout(vreg) o0, o1 = inout(vreg) o1, o2 = inout(vreg) o2, o3 = inout(vreg) o3,
                vt = in(vreg) vt, w0 = in(vreg) w0, w1 = in(vreg) w1, w2 = in(vreg) w2, w3 = in(vreg) w3,
                options(pure, nomem, nostack, preserves_flags),
            );
            vst1q_u16(po0.add(d), o0);
            vst1q_u16(po1.add(d), o1);
            vst1q_u16(po2.add(d), o2);
            vst1q_u16(po3.add(d), o3);
            d += 8;
        }
    }
}

#[target_feature(enable = "fp16")]
unsafe fn axpy_4out_4v<const HD: usize>(
    out: &mut [[u16; HD]; 4],
    vs: [*const u16; 4],
    ws: [[u16; 4]; 4],
) {
    unsafe {
        let (po0, po1, po2, po3) = (
            out[0].as_mut_ptr(),
            out[1].as_mut_ptr(),
            out[2].as_mut_ptr(),
            out[3].as_mut_ptr(),
        );
        let (w00, w01, w02, w03) = (
            vdupq_n_u16(ws[0][0]),
            vdupq_n_u16(ws[0][1]),
            vdupq_n_u16(ws[0][2]),
            vdupq_n_u16(ws[0][3]),
        );
        let (w10, w11, w12, w13) = (
            vdupq_n_u16(ws[1][0]),
            vdupq_n_u16(ws[1][1]),
            vdupq_n_u16(ws[1][2]),
            vdupq_n_u16(ws[1][3]),
        );
        let (w20, w21, w22, w23) = (
            vdupq_n_u16(ws[2][0]),
            vdupq_n_u16(ws[2][1]),
            vdupq_n_u16(ws[2][2]),
            vdupq_n_u16(ws[2][3]),
        );
        let (w30, w31, w32, w33) = (
            vdupq_n_u16(ws[3][0]),
            vdupq_n_u16(ws[3][1]),
            vdupq_n_u16(ws[3][2]),
            vdupq_n_u16(ws[3][3]),
        );
        let mut d = 0usize;
        while d < HD {
            let (mut o0, mut o1, mut o2, mut o3) = (
                vld1q_u16(po0.add(d)),
                vld1q_u16(po1.add(d)),
                vld1q_u16(po2.add(d)),
                vld1q_u16(po3.add(d)),
            );
            let (vt0, vt1, vt2, vt3) = (
                vld1q_u16(vs[0].add(d)),
                vld1q_u16(vs[1].add(d)),
                vld1q_u16(vs[2].add(d)),
                vld1q_u16(vs[3].add(d)),
            );
            core::arch::asm!(
                "fmla {o0:v}.8h, {vt0:v}.8h, {w00:v}.8h", "fmla {o1:v}.8h, {vt0:v}.8h, {w01:v}.8h",
                "fmla {o2:v}.8h, {vt0:v}.8h, {w02:v}.8h", "fmla {o3:v}.8h, {vt0:v}.8h, {w03:v}.8h",
                "fmla {o0:v}.8h, {vt1:v}.8h, {w10:v}.8h", "fmla {o1:v}.8h, {vt1:v}.8h, {w11:v}.8h",
                "fmla {o2:v}.8h, {vt1:v}.8h, {w12:v}.8h", "fmla {o3:v}.8h, {vt1:v}.8h, {w13:v}.8h",
                "fmla {o0:v}.8h, {vt2:v}.8h, {w20:v}.8h", "fmla {o1:v}.8h, {vt2:v}.8h, {w21:v}.8h",
                "fmla {o2:v}.8h, {vt2:v}.8h, {w22:v}.8h", "fmla {o3:v}.8h, {vt2:v}.8h, {w23:v}.8h",
                "fmla {o0:v}.8h, {vt3:v}.8h, {w30:v}.8h", "fmla {o1:v}.8h, {vt3:v}.8h, {w31:v}.8h",
                "fmla {o2:v}.8h, {vt3:v}.8h, {w32:v}.8h", "fmla {o3:v}.8h, {vt3:v}.8h, {w33:v}.8h",
                o0 = inout(vreg) o0, o1 = inout(vreg) o1, o2 = inout(vreg) o2, o3 = inout(vreg) o3,
                vt0 = in(vreg) vt0, vt1 = in(vreg) vt1, vt2 = in(vreg) vt2, vt3 = in(vreg) vt3,
                w00 = in(vreg) w00, w01 = in(vreg) w01, w02 = in(vreg) w02, w03 = in(vreg) w03,
                w10 = in(vreg) w10, w11 = in(vreg) w11, w12 = in(vreg) w12, w13 = in(vreg) w13,
                w20 = in(vreg) w20, w21 = in(vreg) w21, w22 = in(vreg) w22, w23 = in(vreg) w23,
                w30 = in(vreg) w30, w31 = in(vreg) w31, w32 = in(vreg) w32, w33 = in(vreg) w33,
                options(pure, nomem, nostack, preserves_flags),
            );
            vst1q_u16(po0.add(d), o0);
            vst1q_u16(po1.add(d), o1);
            vst1q_u16(po2.add(d), o2);
            vst1q_u16(po3.add(d), o3);
            d += 8;
        }
    }
}

#[target_feature(enable = "fp16")]
unsafe fn f16_to_bf16_row(src: *const u16, dst: *mut u16, len: usize) {
    unsafe {
        let (vr, v1) = (vdupq_n_u32(0x7fff), vdupq_n_u32(1));
        let mut d = 0usize;
        while d < len {
            let (f0, f1): (float32x4_t, float32x4_t);
            core::arch::asm!(
                "fcvtl {lo:v}.4s, {a:v}.4h",
                "fcvtl2 {hi:v}.4s, {a:v}.8h",
                a = in(vreg) vld1q_u16(src.add(d)), lo = out(vreg) f0, hi = out(vreg) f1,
                options(pure, nomem, nostack, preserves_flags),
            );
            vst1q_u16(
                dst.add(d),
                vcombine_u16(f32x4_to_bf16(f0, vr, v1), f32x4_to_bf16(f1, vr, v1)),
            );
            d += 8;
        }
    }
}

fn any_nonzero(w: [u16; 4]) -> bool {
    (w[0] | w[1] | w[2] | w[3]) != 0
}

#[target_feature(enable = "fp16")]
pub(crate) unsafe fn qsa_attend_4h(
    q: &[[u16; 256]; 4],
    k_c: &[u16],
    v_c: &[u16],
    seq_len: usize,
    picked: Option<&[usize]>,
    scale: f32,
    out: &mut [[u16; 256]; 4],
) {
    unsafe {
        let n_tok = picked.map_or(seq_len, <[usize]>::len);
        let mut sc = vec![0.0f32; 4 * n_tok];
        let mut w_f16 = vec![[0u16; 4]; n_tok];
        let mut max_s = [f32::NEG_INFINITY; 4];
        let step_k = |k_i: usize, t: usize, max_s: &mut [f32; 4], sc: &mut [f32]| {
            let dots = dot_4q_k::<256>(q, &k_c[t * 256..(t + 1) * 256]);
            for h in 0..4 {
                let s = dots[h] * scale;
                max_s[h] = max_s[h].max(s);
                sc[h * n_tok + k_i] = s;
            }
        };
        if let Some(sel) = picked {
            for (k_i, &t) in sel.iter().enumerate() {
                step_k(k_i, t, &mut max_s, &mut sc);
            }
        } else {
            for t in 0..seq_len {
                step_k(t, t, &mut max_s, &mut sc);
            }
        }
        let mut inv = [0.0f32; 4];
        for h in 0..4 {
            inv[h] = softmax_row(&mut sc[h * n_tok..(h + 1) * n_tok], n_tok, n_tok, max_s[h]);
        }
        for k_i in 0..n_tok {
            w_f16[k_i] = [
                f32_to_f16_hw(sc[k_i] * inv[0]),
                f32_to_f16_hw(sc[n_tok + k_i] * inv[1]),
                f32_to_f16_hw(sc[2 * n_tok + k_i] * inv[2]),
                f32_to_f16_hw(sc[3 * n_tok + k_i] * inv[3]),
            ];
        }
        *out = [[0u16; 256]; 4];
        if let Some(sel) = picked {
            for (k_i, &t) in sel.iter().enumerate() {
                if any_nonzero(w_f16[k_i]) {
                    axpy_4out_v::<256>(out, &v_c[t * 256..(t + 1) * 256], w_f16[k_i]);
                }
            }
        } else {
            for t in 0..seq_len {
                if any_nonzero(w_f16[t]) {
                    axpy_4out_v::<256>(out, &v_c[t * 256..(t + 1) * 256], w_f16[t]);
                }
            }
        }
    }
}

#[target_feature(enable = "fp16")]
unsafe fn qsa_tile_tiered<const STACK: usize>(
    q: &[[[u16; 256]; 4]],
    n_sub: usize,
    k_c: &[u16],
    v_c: &[u16],
    pos_r0: usize,
    scale: f32,
    out: &mut [[[u16; 256]; 4]],
) {
    unsafe {
        let (k_heads, max_seq, shared) = (q.len(), pos_r0 + n_sub, pos_r0 + 1);
        let mut sc_buf = MaybeUninit::<[[[f32; STACK]; 4]; 4]>::uninit();
        let mut w_buf = MaybeUninit::<[[[u16; 4]; STACK]; 4]>::uninit();
        let (sc, w_f16) = (sc_buf.assume_init_mut(), w_buf.assume_init_mut());
        let mut max_s = [[f32::NEG_INFINITY; 4]; 4];
        let kp = k_c.as_ptr();
        let mut t = 0usize;
        while t + 4 <= shared {
            let ks = [
                kp.add(t * 256),
                kp.add((t + 1) * 256),
                kp.add((t + 2) * 256),
                kp.add((t + 3) * 256),
            ];
            for h in 0..k_heads {
                let d4 = dot_4q_4k::<256>(&q[h], ks);
                for kk in 0..4 {
                    for dr in 0..n_sub {
                        let s = d4[kk][dr] * scale;
                        max_s[h][dr] = max_s[h][dr].max(s);
                        sc[h][dr][t + kk] = s;
                    }
                }
            }
            t += 4;
        }
        while t < max_seq {
            let kt = &k_c[t * 256..(t + 1) * 256];
            for h in 0..k_heads {
                let dots = dot_4q_k::<256>(&q[h], kt);
                for dr in 0..n_sub {
                    if t <= pos_r0 + dr {
                        let s = dots[dr] * scale;
                        max_s[h][dr] = max_s[h][dr].max(s);
                        sc[h][dr][t] = s;
                    } else {
                        sc[h][dr][t] = f32::NEG_INFINITY;
                    }
                }
            }
            t += 1;
        }
        for h in 0..k_heads {
            let mut inv = [0.0f32; 4];
            for dr in 0..n_sub {
                inv[dr] = softmax_row(&mut sc[h][dr], pos_r0 + dr + 1, max_seq, max_s[h][dr]);
            }
            for ti in 0..max_seq {
                let mut w4 = [0u16; 4];
                for dr in 0..n_sub {
                    w4[dr] = f32_to_f16_hw(sc[h][dr][ti] * inv[dr]);
                }
                w_f16[h][ti] = w4;
            }
            out[h] = [[0u16; 256]; 4];
        }
        let vp = v_c.as_ptr();
        let mut ti = 0usize;
        while ti + 4 <= max_seq {
            let vs = [
                vp.add(ti * 256),
                vp.add((ti + 1) * 256),
                vp.add((ti + 2) * 256),
                vp.add((ti + 3) * 256),
            ];
            for h in 0..k_heads {
                let ws = [
                    w_f16[h][ti],
                    w_f16[h][ti + 1],
                    w_f16[h][ti + 2],
                    w_f16[h][ti + 3],
                ];
                if ws.iter().any(|&w| any_nonzero(w)) {
                    axpy_4out_4v::<256>(&mut out[h], vs, ws);
                }
            }
            ti += 4;
        }
        while ti < max_seq {
            let vt = &v_c[ti * 256..(ti + 1) * 256];
            for h in 0..k_heads {
                if any_nonzero(w_f16[h][ti]) {
                    axpy_4out_v::<256>(&mut out[h], vt, w_f16[h][ti]);
                }
            }
            ti += 1;
        }
    }
}

#[target_feature(enable = "fp16")]
pub(crate) unsafe fn qsa_attend_tile(
    q: &[[[u16; 256]; 4]],
    n_sub: usize,
    k_c: &[u16],
    v_c: &[u16],
    pos_r0: usize,
    scale: f32,
    out: &mut [[[u16; 256]; 4]],
) {
    unsafe {
        let max_seq = pos_r0 + n_sub;
        if max_seq <= 256 {
            qsa_tile_tiered::<256>(q, n_sub, k_c, v_c, pos_r0, scale, out);
        } else if max_seq <= 512 {
            qsa_tile_tiered::<512>(q, n_sub, k_c, v_c, pos_r0, scale, out);
        } else {
            qsa_tile_tiered::<2064>(q, n_sub, k_c, v_c, pos_r0, scale, out);
        }
    }
}

#[target_feature(enable = "fp16")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dflash_attend_4h(
    q: &[[u16; 128]; 4],
    ctx_k: &[u16],
    ctx_v: &[u16],
    ctx_begin: usize,
    n_ctx: usize,
    blk_k: &[[u16; 128]],
    blk_v: &[[u16; 128]],
    n_blk: usize,
    scale: f32,
    out: &mut [u16],
) {
    unsafe {
        let n_tot = n_ctx + n_blk;
        let mut sc_u = MaybeUninit::<[[f32; 2064]; 4]>::uninit();
        let mut w_u = MaybeUninit::<[[u16; 4]; 2064]>::uninit();
        let (sc, w_f16) = (sc_u.assume_init_mut(), w_u.assume_init_mut());
        let mut max_s = [f32::NEG_INFINITY; 4];
        for t in 0..n_ctx {
            let p = ctx_begin + t;
            let dots = dot_4q_k::<128>(q, &ctx_k[p * 128..(p + 1) * 128]);
            for (h, (ms, row)) in max_s.iter_mut().zip(sc.iter_mut()).enumerate() {
                let s = dots[h] * scale;
                *ms = ms.max(s);
                row[t] = s;
            }
        }
        for (j, bk) in blk_k.iter().enumerate().take(n_blk) {
            let dots = dot_4q_k::<128>(q, bk);
            for (h, (ms, row)) in max_s.iter_mut().zip(sc.iter_mut()).enumerate() {
                let s = dots[h] * scale;
                *ms = ms.max(s);
                row[n_ctx + j] = s;
            }
        }
        let mut inv = [0.0f32; 4];
        for h in 0..4 {
            inv[h] = softmax_row(&mut sc[h], n_tot, n_tot, max_s[h]);
        }
        for (k_i, wf) in w_f16.iter_mut().enumerate().take(n_tot) {
            *wf = [
                f32_to_f16_hw(sc[0][k_i] * inv[0]),
                f32_to_f16_hw(sc[1][k_i] * inv[1]),
                f32_to_f16_hw(sc[2][k_i] * inv[2]),
                f32_to_f16_hw(sc[3][k_i] * inv[3]),
            ];
        }
        let mut out_f16 = [[0u16; 128]; 4];
        for (t, &wf) in w_f16.iter().enumerate().take(n_ctx) {
            if any_nonzero(wf) {
                let p = ctx_begin + t;
                axpy_4out_v::<128>(&mut out_f16, &ctx_v[p * 128..(p + 1) * 128], wf);
            }
        }
        for (j, bv) in blk_v.iter().enumerate().take(n_blk) {
            let wf = w_f16[n_ctx + j];
            if any_nonzero(wf) {
                axpy_4out_v::<128>(&mut out_f16, bv, wf);
            }
        }
        for h in 0..4 {
            f16_to_bf16_row(out_f16[h].as_ptr(), out[h * 128..].as_mut_ptr(), 128);
        }
    }
}

#[target_feature(enable = "fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn dflash_tile_tiered<const STACK: usize>(
    q: &[[[u16; 128]; 4]; 2],
    r0: usize,
    ctx_k: &[u16],
    ctx_v: &[u16],
    n_ctx: usize,
    blk_k: &[[u16; 128]],
    blk_v: &[[u16; 128]],
    scale: f32,
    out: &mut [[[u16; 128]; 4]; 2],
) {
    unsafe {
        let (max_blk, n_tot) = (r0 + 4, n_ctx + r0 + 4);
        let mut sc_buf = MaybeUninit::<[[[f32; STACK]; 4]; 2]>::uninit();
        let mut w_buf = MaybeUninit::<[[[u16; 4]; STACK]; 2]>::uninit();
        let (sc, w_f16) = (sc_buf.assume_init_mut(), w_buf.assume_init_mut());
        let mut max_s = [[f32::NEG_INFINITY; 4]; 2];
        let ck = ctx_k.as_ptr();
        let mut t = 0usize;
        while t + 4 <= n_ctx {
            let ks = [
                ck.add(t * 128),
                ck.add((t + 1) * 128),
                ck.add((t + 2) * 128),
                ck.add((t + 3) * 128),
            ];
            for h in 0..2 {
                let d4 = dot_4q_4k::<128>(&q[h], ks);
                for kk in 0..4 {
                    for dr in 0..4 {
                        let s = d4[kk][dr] * scale;
                        max_s[h][dr] = max_s[h][dr].max(s);
                        sc[h][dr][t + kk] = s;
                    }
                }
            }
            t += 4;
        }
        while t < n_ctx {
            let kt = &ctx_k[t * 128..(t + 1) * 128];
            for h in 0..2 {
                let dots = dot_4q_k::<128>(&q[h], kt);
                for dr in 0..4 {
                    let s = dots[dr] * scale;
                    max_s[h][dr] = max_s[h][dr].max(s);
                    sc[h][dr][t] = s;
                }
            }
            t += 1;
        }
        for j in 0..max_blk {
            for h in 0..2 {
                let dots = dot_4q_k::<128>(&q[h], &blk_k[j]);
                for dr in 0..4 {
                    if j <= r0 + dr {
                        let s = dots[dr] * scale;
                        max_s[h][dr] = max_s[h][dr].max(s);
                        sc[h][dr][n_ctx + j] = s;
                    } else {
                        sc[h][dr][n_ctx + j] = f32::NEG_INFINITY;
                    }
                }
            }
        }
        for h in 0..2 {
            let mut inv = [0.0f32; 4];
            for dr in 0..4 {
                inv[dr] = softmax_row(&mut sc[h][dr], n_ctx + r0 + dr + 1, n_tot, max_s[h][dr]);
            }
            for ti in 0..n_tot {
                w_f16[h][ti] = [
                    f32_to_f16_hw(sc[h][0][ti] * inv[0]),
                    f32_to_f16_hw(sc[h][1][ti] * inv[1]),
                    f32_to_f16_hw(sc[h][2][ti] * inv[2]),
                    f32_to_f16_hw(sc[h][3][ti] * inv[3]),
                ];
            }
        }
        let mut out_f16 = [[[0u16; 128]; 4]; 2];
        let cv = ctx_v.as_ptr();
        let mut ti = 0usize;
        while ti + 4 <= n_ctx {
            let vs = [
                cv.add(ti * 128),
                cv.add((ti + 1) * 128),
                cv.add((ti + 2) * 128),
                cv.add((ti + 3) * 128),
            ];
            for h in 0..2 {
                let ws = [
                    w_f16[h][ti],
                    w_f16[h][ti + 1],
                    w_f16[h][ti + 2],
                    w_f16[h][ti + 3],
                ];
                if ws.iter().any(|&w| any_nonzero(w)) {
                    axpy_4out_4v::<128>(&mut out_f16[h], vs, ws);
                }
            }
            ti += 4;
        }
        while ti < n_ctx {
            let vt = &ctx_v[ti * 128..(ti + 1) * 128];
            for h in 0..2 {
                if any_nonzero(w_f16[h][ti]) {
                    axpy_4out_v::<128>(&mut out_f16[h], vt, w_f16[h][ti]);
                }
            }
            ti += 1;
        }
        for j in 0..max_blk {
            for h in 0..2 {
                if any_nonzero(w_f16[h][n_ctx + j]) {
                    axpy_4out_v::<128>(&mut out_f16[h], &blk_v[j], w_f16[h][n_ctx + j]);
                }
            }
        }
        for h in 0..2 {
            for dr in 0..4 {
                f16_to_bf16_row(out_f16[h][dr].as_ptr(), out[h][dr].as_mut_ptr(), 128);
            }
        }
    }
}

#[target_feature(enable = "fp16")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dflash_attend_tile(
    q: &[[[u16; 128]; 4]; 2],
    r0: usize,
    ctx_k: &[u16],
    ctx_v: &[u16],
    n_ctx: usize,
    blk_k: &[[u16; 128]],
    blk_v: &[[u16; 128]],
    scale: f32,
    out: &mut [[[u16; 128]; 4]; 2],
) {
    unsafe {
        let n_tot = n_ctx + r0 + 4;
        if n_tot <= 256 {
            dflash_tile_tiered::<256>(q, r0, ctx_k, ctx_v, n_ctx, blk_k, blk_v, scale, out);
        } else if n_tot <= 512 {
            dflash_tile_tiered::<512>(q, r0, ctx_k, ctx_v, n_ctx, blk_k, blk_v, scale, out);
        } else if n_tot <= 1024 {
            dflash_tile_tiered::<1024>(q, r0, ctx_k, ctx_v, n_ctx, blk_k, blk_v, scale, out);
        } else {
            dflash_tile_tiered::<2064>(q, r0, ctx_k, ctx_v, n_ctx, blk_k, blk_v, scale, out);
        }
    }
}
