//! AArch64 NEON and ARMv8.2 ASIMDHP kernels.

#![cfg(target_arch = "aarch64")]

use super::gguf::{bf16_to_f32, f32_to_bf16};
use super::math::{fast_exp, silu};
use core::arch::aarch64::*;

#[inline(always)]
pub(super) unsafe fn f32x4_to_bf16(v: float32x4_t, vr: uint32x4_t, v1: uint32x4_t) -> uint16x4_t {
    unsafe {
        let u = vreinterpretq_u32_f32(v);
        vshrn_n_u32::<16>(vaddq_u32(
            u,
            vaddq_u32(vr, vandq_u32(vshrq_n_u32::<16>(u), v1)),
        ))
    }
}

#[inline(always)]
unsafe fn bf16x8_to_f32(u: uint16x8_t) -> (float32x4_t, float32x4_t) {
    unsafe {
        (
            vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(u))),
            vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(u))),
        )
    }
}

#[inline]
#[target_feature(enable = "fp16")]
pub(super) unsafe fn f32_to_f16_hw(x: f32) -> u16 {
    let out: u32;
    unsafe {
        core::arch::asm!(
            "fcvt h0, {x:s}",
            "fmov {o:w}, s0",
            x = in(vreg) x,
            o = out(reg) out,
            out("v0") _,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out as u16
}

#[inline(always)]
unsafe fn exp_f32x4(x: float32x4_t) -> float32x4_t {
    unsafe {
        let xc = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0)), vdupq_n_f32(-88.0));
        let kf = vrndnq_f32(vmulq_f32(xc, vdupq_n_f32(core::f32::consts::LOG2_E)));
        let r = vfmsq_f32(xc, kf, vdupq_n_f32(core::f32::consts::LN_2));
        let p = vfmaq_f32(vdupq_n_f32(0.041_666_668), r, vdupq_n_f32(0.008_333_334));
        let p = vfmaq_f32(vdupq_n_f32(0.166_666_67), r, p);
        let p = vfmaq_f32(vdupq_n_f32(0.5), r, p);
        let p = vfmaq_f32(vdupq_n_f32(1.0), r, p);
        let p = vfmaq_f32(vdupq_n_f32(1.0), r, p);
        let ki = vaddq_s32(vcvtq_s32_f32(kf), vdupq_n_s32(127));
        vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32::<23>(ki)))
    }
}

#[inline(always)]
unsafe fn sigmoid_f32x4(x: float32x4_t) -> float32x4_t {
    unsafe {
        let one = vdupq_n_f32(1.0);
        vdivq_f32(one, vaddq_f32(one, exp_f32x4(vnegq_f32(x))))
    }
}

#[inline(always)]
pub(super) unsafe fn softmax_row(sc: &mut [f32], lim: usize, n_tot: usize, max_v: f32) -> f32 {
    unsafe {
        let p = sc.as_mut_ptr();
        let vm = vdupq_n_f32(max_v);
        let mut vsum = vdupq_n_f32(0.0);
        let mut t = 0usize;
        while t + 4 <= lim {
            let e = exp_f32x4(vsubq_f32(vld1q_f32(p.add(t)), vm));
            vst1q_f32(p.add(t), e);
            vsum = vaddq_f32(vsum, e);
            t += 4;
        }
        let mut sum = vaddvq_f32(vsum);
        while t < lim {
            let e = fast_exp(*p.add(t) - max_v);
            *p.add(t) = e;
            sum += e;
            t += 1;
        }
        while t < n_tot {
            *p.add(t) = 0.0;
            t += 1;
        }
        sum.recip()
    }
}

#[inline]
pub(crate) unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    unsafe {
        let (n, pa, pb) = (a.len(), a.as_ptr(), b.as_ptr());
        let (mut s0, mut s1, mut s2, mut s3) = (
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
        );
        let mut i = 0usize;
        while i + 16 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            s1 = vfmaq_f32(s1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
            s2 = vfmaq_f32(s2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
            s3 = vfmaq_f32(s3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
            i += 16;
        }
        let mut s = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
        while i + 4 <= n {
            s = vfmaq_f32(s, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            i += 4;
        }
        let mut acc = vaddvq_f32(s);
        while i < n {
            acc += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        acc
    }
}

#[inline]
pub(crate) unsafe fn axpy_bf16(dst: &mut [f32], src: &[u16], alpha: f32) {
    unsafe {
        let (n, pd, ps, va) = (
            dst.len(),
            dst.as_mut_ptr(),
            src.as_ptr(),
            vdupq_n_f32(alpha),
        );
        let mut i = 0usize;
        while i + 8 <= n {
            let (s0, s1) = bf16x8_to_f32(vld1q_u16(ps.add(i)));
            vst1q_f32(pd.add(i), vfmaq_f32(vld1q_f32(pd.add(i)), s0, va));
            vst1q_f32(pd.add(i + 4), vfmaq_f32(vld1q_f32(pd.add(i + 4)), s1, va));
            i += 8;
        }
        while i < n {
            *pd.add(i) += alpha * bf16_to_f32(*ps.add(i));
            i += 1;
        }
    }
}

#[inline]
pub(crate) unsafe fn axpy_sumsq(dst: &mut [f32], src: &[u16], alpha: f32) -> f32 {
    unsafe {
        let (n, pd, ps, va) = (
            dst.len(),
            dst.as_mut_ptr(),
            src.as_ptr(),
            vdupq_n_f32(alpha),
        );
        let (mut s0, mut s1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut i = 0usize;
        while i + 8 <= n {
            let (x0, x1) = bf16x8_to_f32(vld1q_u16(ps.add(i)));
            let d0 = vfmaq_f32(vld1q_f32(pd.add(i)), x0, va);
            let d1 = vfmaq_f32(vld1q_f32(pd.add(i + 4)), x1, va);
            vst1q_f32(pd.add(i), d0);
            vst1q_f32(pd.add(i + 4), d1);
            s0 = vfmaq_f32(s0, d0, d0);
            s1 = vfmaq_f32(s1, d1, d1);
            i += 8;
        }
        let mut ss = vaddvq_f32(vaddq_f32(s0, s1));
        while i < n {
            let v = *pd.add(i) + alpha * bf16_to_f32(*ps.add(i));
            *pd.add(i) = v;
            ss += v * v;
            i += 1;
        }
        ss
    }
}

#[inline]
pub(crate) unsafe fn dot_bf16_f32(w: &[u16], x: &[f32]) -> f32 {
    unsafe {
        let (n, pw, px) = (x.len(), w.as_ptr(), x.as_ptr());
        let (mut s0, mut s1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut i = 0usize;
        while i + 8 <= n {
            let (lo, hi) = bf16x8_to_f32(vld1q_u16(pw.add(i)));
            s0 = vfmaq_f32(s0, lo, vld1q_f32(px.add(i)));
            s1 = vfmaq_f32(s1, hi, vld1q_f32(px.add(i + 4)));
            i += 8;
        }
        let mut acc = vaddvq_f32(vaddq_f32(s0, s1));
        while i < n {
            acc += bf16_to_f32(*pw.add(i)) * *px.add(i);
            i += 1;
        }
        acc
    }
}

#[inline]
pub(crate) unsafe fn dot_bf16(a: &[u16], b: &[u16]) -> f32 {
    unsafe {
        let (n, pa, pb) = (a.len(), a.as_ptr(), b.as_ptr());
        let (mut s0, mut s1, mut s2, mut s3) = (
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
        );
        let mut i = 0usize;
        while i + 16 <= n {
            let (a0, a1) = bf16x8_to_f32(vld1q_u16(pa.add(i)));
            let (b0, b1) = bf16x8_to_f32(vld1q_u16(pb.add(i)));
            let (a2, a3) = bf16x8_to_f32(vld1q_u16(pa.add(i + 8)));
            let (b2, b3) = bf16x8_to_f32(vld1q_u16(pb.add(i + 8)));
            s0 = vfmaq_f32(s0, a0, b0);
            s1 = vfmaq_f32(s1, a1, b1);
            s2 = vfmaq_f32(s2, a2, b2);
            s3 = vfmaq_f32(s3, a3, b3);
            i += 16;
        }
        let mut acc = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        while i < n {
            acc += bf16_to_f32(*pa.add(i)) * bf16_to_f32(*pb.add(i));
            i += 1;
        }
        acc
    }
}

#[inline]
pub(crate) unsafe fn bf16_to_f32_slice(src: &[u16], dst: &mut [f32]) {
    unsafe {
        let (n, ps, pd) = (src.len(), src.as_ptr(), dst.as_mut_ptr());
        let mut i = 0usize;
        while i + 8 <= n {
            let (lo, hi) = bf16x8_to_f32(vld1q_u16(ps.add(i)));
            vst1q_f32(pd.add(i), lo);
            vst1q_f32(pd.add(i + 4), hi);
            i += 8;
        }
        while i < n {
            *pd.add(i) = bf16_to_f32(*ps.add(i));
            i += 1;
        }
    }
}

#[inline]
pub(crate) unsafe fn f32_to_bf16_slice(src: &[f32], dst: &mut [u16]) {
    unsafe {
        let (n, ps, pd) = (src.len(), src.as_ptr(), dst.as_mut_ptr());
        let (vr, v1) = (vdupq_n_u32(0x7fff), vdupq_n_u32(1));
        let mut i = 0usize;
        while i + 8 <= n {
            let b0 = f32x4_to_bf16(vld1q_f32(ps.add(i)), vr, v1);
            let b1 = f32x4_to_bf16(vld1q_f32(ps.add(i + 4)), vr, v1);
            vst1q_u16(pd.add(i), vcombine_u16(b0, b1));
            i += 8;
        }
        while i < n {
            *pd.add(i) = f32_to_bf16(*ps.add(i));
            i += 1;
        }
    }
}

#[inline]
#[target_feature(enable = "fp16")]
pub(crate) unsafe fn bf16_to_f16_slice(src: &[u16], dst: &mut [u16]) {
    unsafe {
        let (n, ps, pd) = (src.len(), src.as_ptr(), dst.as_mut_ptr());
        let mut i = 0usize;
        while i + 8 <= n {
            let (f0, f1) = bf16x8_to_f32(vld1q_u16(ps.add(i)));
            let out: uint16x8_t;
            core::arch::asm!(
                "fcvtn {o:v}.4h, {a:v}.4s",
                "fcvtn2 {o:v}.8h, {b:v}.4s",
                a = in(vreg) f0,
                b = in(vreg) f1,
                o = out(vreg) out,
                options(pure, nomem, nostack, preserves_flags),
            );
            vst1q_u16(pd.add(i), out);
            i += 8;
        }
        while i < n {
            *pd.add(i) = f32_to_f16_hw(bf16_to_f32(*ps.add(i)));
            i += 1;
        }
    }
}

#[inline]
pub(crate) unsafe fn norm_to_bf16(x: &[f32], w: &[f32], inv_rms: f32, out: &mut [u16]) {
    unsafe {
        let (n, px, pw, pb) = (x.len(), x.as_ptr(), w.as_ptr(), out.as_mut_ptr());
        let (vi, vr, v1) = (vdupq_n_f32(inv_rms), vdupq_n_u32(0x7fff), vdupq_n_u32(1));
        let mut i = 0usize;
        while i + 8 <= n {
            let y0 = vmulq_f32(vmulq_f32(vld1q_f32(px.add(i)), vi), vld1q_f32(pw.add(i)));
            let y1 = vmulq_f32(
                vmulq_f32(vld1q_f32(px.add(i + 4)), vi),
                vld1q_f32(pw.add(i + 4)),
            );
            vst1q_u16(
                pb.add(i),
                vcombine_u16(f32x4_to_bf16(y0, vr, v1), f32x4_to_bf16(y1, vr, v1)),
            );
            i += 8;
        }
        while i < n {
            *pb.add(i) = f32_to_bf16(*px.add(i) * inv_rms * *pw.add(i));
            i += 1;
        }
    }
}

#[inline]
pub(crate) unsafe fn norm_f32_bf16(
    x: &[f32],
    w: &[f32],
    inv_rms: f32,
    out_f: &mut [f32],
    out_b: &mut [u16],
) {
    unsafe {
        let (n, px, pw, pf, pb) = (
            x.len(),
            x.as_ptr(),
            w.as_ptr(),
            out_f.as_mut_ptr(),
            out_b.as_mut_ptr(),
        );
        let (vi, vr, v1) = (vdupq_n_f32(inv_rms), vdupq_n_u32(0x7fff), vdupq_n_u32(1));
        let mut i = 0usize;
        while i + 8 <= n {
            let y0 = vmulq_f32(vmulq_f32(vld1q_f32(px.add(i)), vi), vld1q_f32(pw.add(i)));
            let y1 = vmulq_f32(
                vmulq_f32(vld1q_f32(px.add(i + 4)), vi),
                vld1q_f32(pw.add(i + 4)),
            );
            vst1q_f32(pf.add(i), y0);
            vst1q_f32(pf.add(i + 4), y1);
            vst1q_u16(
                pb.add(i),
                vcombine_u16(f32x4_to_bf16(y0, vr, v1), f32x4_to_bf16(y1, vr, v1)),
            );
            i += 8;
        }
        while i < n {
            let v = *px.add(i) * inv_rms * *pw.add(i);
            *pf.add(i) = v;
            *pb.add(i) = f32_to_bf16(v);
            i += 1;
        }
    }
}

#[inline]
pub(crate) unsafe fn sum_4core_scores(
    raw: &[u16],
    stride: usize,
    start: usize,
    count: usize,
    scale: f32,
    out: &mut [f32],
) {
    unsafe {
        let p0 = raw.as_ptr().add(start);
        let p1 = raw.as_ptr().add(stride + start);
        let p2 = raw.as_ptr().add(2 * stride + start);
        let p3 = raw.as_ptr().add(3 * stride + start);
        let (po, vs) = (out.as_mut_ptr(), vdupq_n_f32(scale));
        let mut r = 0usize;
        while r + 8 <= count {
            let (l0, h0) = bf16x8_to_f32(vld1q_u16(p0.add(r)));
            let (l1, h1) = bf16x8_to_f32(vld1q_u16(p1.add(r)));
            let (l2, h2) = bf16x8_to_f32(vld1q_u16(p2.add(r)));
            let (l3, h3) = bf16x8_to_f32(vld1q_u16(p3.add(r)));
            let lo = vaddq_f32(vaddq_f32(l0, l1), vaddq_f32(l2, l3));
            let hi = vaddq_f32(vaddq_f32(h0, h1), vaddq_f32(h2, h3));
            vst1q_f32(po.add(r), vmulq_f32(lo, vs));
            vst1q_f32(po.add(r + 4), vmulq_f32(hi, vs));
            r += 8;
        }
        while r < count {
            *po.add(r) = (bf16_to_f32(*p0.add(r))
                + bf16_to_f32(*p1.add(r))
                + bf16_to_f32(*p2.add(r))
                + bf16_to_f32(*p3.add(r)))
                * scale;
            r += 1;
        }
    }
}

#[inline]
unsafe fn bf16_inv_rms(ps: *const u16, n: usize, eps: f32) -> f32 {
    unsafe {
        let (mut s0, mut s1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut i = 0usize;
        while i + 8 <= n {
            let (f0, f1) = bf16x8_to_f32(vld1q_u16(ps.add(i)));
            s0 = vfmaq_f32(s0, f0, f0);
            s1 = vfmaq_f32(s1, f1, f1);
            i += 8;
        }
        (vaddvq_f32(vaddq_f32(s0, s1)) / (n as f32) + eps)
            .sqrt()
            .recip()
    }
}

#[inline]
pub(crate) unsafe fn rms_rope_bf16(
    src: &[u16],
    norm_w: &[f32],
    cos_t: &[f32],
    sin_t: &[f32],
    eps: f32,
    out: &mut [u16],
) {
    unsafe {
        let (n, half) = (src.len(), cos_t.len());
        let (ps, pw, po) = (src.as_ptr(), norm_w.as_ptr(), out.as_mut_ptr());
        let (vi, vr, v1) = (
            vdupq_n_f32(bf16_inv_rms(ps, n, eps)),
            vdupq_n_u32(0x7fff),
            vdupq_n_u32(1),
        );
        let (pc, pn, mut j) = (cos_t.as_ptr(), sin_t.as_ptr(), 0usize);
        while j + 4 <= half {
            let fa = vmulq_f32(
                vmulq_f32(
                    vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(ps.add(j)))),
                    vi,
                ),
                vld1q_f32(pw.add(j)),
            );
            let fb = vmulq_f32(
                vmulq_f32(
                    vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(ps.add(j + half)))),
                    vi,
                ),
                vld1q_f32(pw.add(j + half)),
            );
            let (vc, vs) = (vld1q_f32(pc.add(j)), vld1q_f32(pn.add(j)));
            vst1_u16(
                po.add(j),
                f32x4_to_bf16(vfmsq_f32(vmulq_f32(fa, vc), fb, vs), vr, v1),
            );
            vst1_u16(
                po.add(j + half),
                f32x4_to_bf16(vfmaq_f32(vmulq_f32(fa, vs), fb, vc), vr, v1),
            );
            j += 4;
        }
        let mut k = 2 * half;
        while k + 8 <= n {
            let (l, h) = bf16x8_to_f32(vld1q_u16(ps.add(k)));
            let f0 = vmulq_f32(vmulq_f32(l, vi), vld1q_f32(pw.add(k)));
            let f1 = vmulq_f32(vmulq_f32(h, vi), vld1q_f32(pw.add(k + 4)));
            vst1q_u16(
                po.add(k),
                vcombine_u16(f32x4_to_bf16(f0, vr, v1), f32x4_to_bf16(f1, vr, v1)),
            );
            k += 8;
        }
    }
}

#[inline]
#[target_feature(enable = "fp16")]
pub(crate) unsafe fn rms_rope_f16(
    src: &[u16],
    norm_w: &[f32],
    cos_t: &[f32],
    sin_t: &[f32],
    eps: f32,
    out: &mut [u16],
) {
    unsafe {
        let (n, half) = (src.len(), cos_t.len());
        let (ps, pw, po) = (src.as_ptr(), norm_w.as_ptr(), out.as_mut_ptr());
        let vi = vdupq_n_f32(bf16_inv_rms(ps, n, eps));
        let (pc, pn, mut j) = (cos_t.as_ptr(), sin_t.as_ptr(), 0usize);
        while j + 4 <= half {
            let fa = vmulq_f32(
                vmulq_f32(
                    vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(ps.add(j)))),
                    vi,
                ),
                vld1q_f32(pw.add(j)),
            );
            let fb = vmulq_f32(
                vmulq_f32(
                    vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(ps.add(j + half)))),
                    vi,
                ),
                vld1q_f32(pw.add(j + half)),
            );
            let (vc, vs) = (vld1q_f32(pc.add(j)), vld1q_f32(pn.add(j)));
            let (ra, rb) = (
                vfmsq_f32(vmulq_f32(fa, vc), fb, vs),
                vfmaq_f32(vmulq_f32(fa, vs), fb, vc),
            );
            let (ha, hb): (uint16x4_t, uint16x4_t);
            core::arch::asm!(
                "fcvtn {ha:v}.4h, {ra:v}.4s",
                "fcvtn {hb:v}.4h, {rb:v}.4s",
                ra = in(vreg) ra, rb = in(vreg) rb, ha = out(vreg) ha, hb = out(vreg) hb,
                options(pure, nomem, nostack, preserves_flags),
            );
            vst1_u16(po.add(j), ha);
            vst1_u16(po.add(j + half), hb);
            j += 4;
        }
        let mut k = 2 * half;
        while k + 8 <= n {
            let (l, h) = bf16x8_to_f32(vld1q_u16(ps.add(k)));
            let f0 = vmulq_f32(vmulq_f32(l, vi), vld1q_f32(pw.add(k)));
            let f1 = vmulq_f32(vmulq_f32(h, vi), vld1q_f32(pw.add(k + 4)));
            let hv: uint16x8_t;
            core::arch::asm!(
                "fcvtn {h:v}.4h, {a:v}.4s",
                "fcvtn2 {h:v}.8h, {b:v}.4s",
                a = in(vreg) f0, b = in(vreg) f1, h = out(vreg) hv,
                options(pure, nomem, nostack, preserves_flags),
            );
            vst1q_u16(po.add(k), hv);
            k += 8;
        }
    }
}

#[inline]
#[target_feature(enable = "fp16")]
pub(crate) unsafe fn qsa_gate_bf16(out_f16: &[u16], g_bf16: &[u16], dst: &mut [u16]) {
    unsafe {
        let (n, po, pg, pd) = (
            out_f16.len(),
            out_f16.as_ptr(),
            g_bf16.as_ptr(),
            dst.as_mut_ptr(),
        );
        let (vr, v1) = (vdupq_n_u32(0x7fff), vdupq_n_u32(1));
        let mut i = 0usize;
        while i + 8 <= n {
            let (o0, o1): (float32x4_t, float32x4_t);
            core::arch::asm!(
                "fcvtl {lo:v}.4s, {a:v}.4h",
                "fcvtl2 {hi:v}.4s, {a:v}.8h",
                a = in(vreg) vld1q_u16(po.add(i)), lo = out(vreg) o0, hi = out(vreg) o1,
                options(pure, nomem, nostack, preserves_flags),
            );
            let (g0, g1) = bf16x8_to_f32(vld1q_u16(pg.add(i)));
            let y0 = vmulq_f32(o0, sigmoid_f32x4(g0));
            let y1 = vmulq_f32(o1, sigmoid_f32x4(g1));
            vst1q_u16(
                pd.add(i),
                vcombine_u16(f32x4_to_bf16(y0, vr, v1), f32x4_to_bf16(y1, vr, v1)),
            );
            i += 8;
        }
    }
}

#[inline(always)]
fn min_slot(slot_top: &[(u32, f32); 16]) -> (f32, usize) {
    let (mut mv, mut mp) = (slot_top[0].1, 0usize);
    for (j, &(_, v)) in slot_top.iter().enumerate().skip(1) {
        if v < mv {
            (mv, mp) = (v, j);
        }
    }
    (mv, mp)
}

#[inline]
pub(crate) unsafe fn top16_bf16(logits: &[u16], row_start: usize, slot_top: &mut [(u32, f32); 16]) {
    unsafe {
        let (mut min_v, mut min_p) = min_slot(slot_top);
        let (n, ptr, mut r) = (logits.len(), logits.as_ptr(), 0usize);
        while r + 8 <= n {
            let (f0, f1) = bf16x8_to_f32(vld1q_u16(ptr.add(r)));
            if vmaxvq_f32(vmaxq_f32(f0, f1)) > min_v {
                for k in 0..8 {
                    let v = bf16_to_f32(*ptr.add(r + k));
                    if v > min_v {
                        slot_top[min_p] = ((row_start + r + k) as u32, v);
                        (min_v, min_p) = min_slot(slot_top);
                    }
                }
            }
            r += 8;
        }
        while r < n {
            let v = bf16_to_f32(*ptr.add(r));
            if v > min_v {
                slot_top[min_p] = ((row_start + r) as u32, v);
                (min_v, min_p) = min_slot(slot_top);
            }
            r += 1;
        }
    }
}

#[inline]
pub(crate) unsafe fn argmax_bf16(
    logits: &[u16],
    row_start: usize,
    best_id: &mut u32,
    best_val: &mut f32,
) {
    unsafe {
        let (n, ptr, mut r) = (logits.len(), logits.as_ptr(), 0usize);
        let (mut bv, mut bi) = (*best_val, *best_id);
        while r + 16 <= n {
            let (a0, a1) = bf16x8_to_f32(vld1q_u16(ptr.add(r)));
            let (b0, b1) = bf16x8_to_f32(vld1q_u16(ptr.add(r + 8)));
            if vmaxvq_f32(vmaxq_f32(vmaxq_f32(a0, a1), vmaxq_f32(b0, b1))) > bv {
                for k in 0..16 {
                    let v = bf16_to_f32(*ptr.add(r + k));
                    if v > bv {
                        (bv, bi) = (v, (row_start + r + k) as u32);
                    }
                }
            }
            r += 16;
        }
        while r < n {
            let v = bf16_to_f32(*ptr.add(r));
            if v > bv {
                (bv, bi) = (v, (row_start + r) as u32);
            }
            r += 1;
        }
        (*best_id, *best_val) = (bi, bv);
    }
}

#[target_feature(enable = "fp16")]
pub(crate) unsafe fn gdn_rankk_shadow(
    col_f16: &mut [u16],
    col_bf16: &mut [u16],
    gamma: f32,
    u: &[f32],
    k_f16: &[[u16; 128]],
) {
    unsafe {
        let (n_acc, pc, pb) = (u.len(), col_f16.as_mut_ptr(), col_bf16.as_mut_ptr());
        core::arch::asm!("prfm pstl1keep, [{p}, #512]", p = in(reg) pc, options(nostack, preserves_flags));
        let vg = vdupq_n_u16(f32_to_f16_hw(gamma));
        let mut vu = [vdupq_n_u16(0); 32];
        for m in 0..n_acc {
            vu[m] = vdupq_n_u16(f32_to_f16_hw(u[m]));
        }
        let (vr, v1) = (vdupq_n_u32(0x7fff), vdupq_n_u32(1));
        let mut d = 0usize;
        while d < 128 {
            let (mut s0, mut s1) = (vld1q_u16(pc.add(d)), vld1q_u16(pc.add(d + 8)));
            core::arch::asm!(
                "fmul {s0:v}.8h, {s0:v}.8h, {vg:v}.8h",
                "fmul {s1:v}.8h, {s1:v}.8h, {vg:v}.8h",
                s0 = inout(vreg) s0, s1 = inout(vreg) s1, vg = in(vreg) vg,
                options(pure, nomem, nostack, preserves_flags),
            );
            for m in 0..n_acc {
                let pk = k_f16[m].as_ptr();
                let (k0, k1, um) = (vld1q_u16(pk.add(d)), vld1q_u16(pk.add(d + 8)), vu[m]);
                core::arch::asm!(
                    "fmla {s0:v}.8h, {k0:v}.8h, {um:v}.8h",
                    "fmla {s1:v}.8h, {k1:v}.8h, {um:v}.8h",
                    s0 = inout(vreg) s0, s1 = inout(vreg) s1,
                    k0 = in(vreg) k0, k1 = in(vreg) k1, um = in(vreg) um,
                    options(pure, nomem, nostack, preserves_flags),
                );
            }
            vst1q_u16(pc.add(d), s0);
            vst1q_u16(pc.add(d + 8), s1);
            let (f0l, f0h, f1l, f1h): (float32x4_t, float32x4_t, float32x4_t, float32x4_t);
            core::arch::asm!(
                "fcvtl {f0l:v}.4s, {s0:v}.4h", "fcvtl2 {f0h:v}.4s, {s0:v}.8h",
                "fcvtl {f1l:v}.4s, {s1:v}.4h", "fcvtl2 {f1h:v}.4s, {s1:v}.8h",
                s0 = in(vreg) s0, s1 = in(vreg) s1,
                f0l = out(vreg) f0l, f0h = out(vreg) f0h, f1l = out(vreg) f1l, f1h = out(vreg) f1h,
                options(pure, nomem, nostack, preserves_flags),
            );
            vst1q_u16(
                pb.add(d),
                vcombine_u16(f32x4_to_bf16(f0l, vr, v1), f32x4_to_bf16(f0h, vr, v1)),
            );
            vst1q_u16(
                pb.add(d + 8),
                vcombine_u16(f32x4_to_bf16(f1l, vr, v1), f32x4_to_bf16(f1h, vr, v1)),
            );
            d += 16;
        }
    }
}

#[inline]
pub(crate) unsafe fn ple_conv_add(
    gv: &[f32],
    gvn: &[f32],
    cw_last: &[f32],
    prev: &[(&[f32], &[f32])],
    hdst: &mut [f32],
    st_w: &mut [f32],
) {
    unsafe {
        let (n, pgv, pgvn, pcw, ph, psw) = (
            gv.len(),
            gv.as_ptr(),
            gvn.as_ptr(),
            cw_last.as_ptr(),
            hdst.as_mut_ptr(),
            st_w.as_mut_ptr(),
        );
        let one = vdupq_n_f32(1.0);
        let mut i = 0usize;
        while i + 4 <= n {
            let cur = vld1q_f32(pgvn.add(i));
            vst1q_f32(psw.add(i), cur);
            let mut acc = vmulq_f32(cur, vld1q_f32(pcw.add(i)));
            for &(old, cwt) in prev {
                acc = vfmaq_f32(
                    acc,
                    vld1q_f32(old.as_ptr().add(i)),
                    vld1q_f32(cwt.as_ptr().add(i)),
                );
            }
            let s = vdivq_f32(acc, vaddq_f32(one, exp_f32x4(vnegq_f32(acc))));
            vst1q_f32(
                ph.add(i),
                vaddq_f32(vld1q_f32(ph.add(i)), vaddq_f32(vld1q_f32(pgv.add(i)), s)),
            );
            i += 4;
        }
        while i < n {
            let cur = gvn[i];
            st_w[i] = cur;
            let mut acc = cur * cw_last[i];
            for &(old, cwt) in prev {
                acc += old[i] * cwt[i];
            }
            hdst[i] += gv[i] + silu(acc);
            i += 1;
        }
    }
}

#[inline]
pub(crate) unsafe fn conv_prep_row(
    xb: &[f32],
    xp: Option<&[f32]>,
    b0: &[f32],
    b1: &[f32],
    cb: &[u16],
    dst: &mut [u16],
) {
    unsafe {
        let (pxb, pb0, pd) = (xb.as_ptr(), b0.as_ptr(), dst.as_mut_ptr());
        let (vr, v1) = (vdupq_n_u32(0x7fff), vdupq_n_u32(1));
        for g in 0..128usize {
            let vd0 = vdupq_n_f32(bf16_to_f32(cb[g]));
            let vd1 = vdupq_n_f32(bf16_to_f32(cb[128 + g]));
            for off in [0usize, 8] {
                let i = g * 16 + off;
                let mut y0 =
                    vmulq_f32(vaddq_f32(vld1q_f32(pb0.add(i)), vd0), vld1q_f32(pxb.add(i)));
                let mut y1 = vmulq_f32(
                    vaddq_f32(vld1q_f32(pb0.add(i + 4)), vd0),
                    vld1q_f32(pxb.add(i + 4)),
                );
                if let Some(xs) = xp {
                    let (pxp, pb1) = (xs.as_ptr(), b1.as_ptr());
                    y0 = vfmaq_f32(
                        y0,
                        vaddq_f32(vld1q_f32(pb1.add(i)), vd1),
                        vld1q_f32(pxp.add(i)),
                    );
                    y1 = vfmaq_f32(
                        y1,
                        vaddq_f32(vld1q_f32(pb1.add(i + 4)), vd1),
                        vld1q_f32(pxp.add(i + 4)),
                    );
                }
                vst1q_u16(
                    pd.add(i),
                    vcombine_u16(f32x4_to_bf16(y0, vr, v1), f32x4_to_bf16(y1, vr, v1)),
                );
            }
        }
    }
}

#[inline]
pub(crate) unsafe fn conv_finish_row(
    ob: &[u16],
    op: Option<&[u16]>,
    b0: &[f32],
    b1: &[f32],
    cb: &[u16],
    xb: &mut [f32],
) -> f32 {
    unsafe {
        let (pob, pb0, pxb) = (ob.as_ptr(), b0.as_ptr(), xb.as_mut_ptr());
        let (mut s0, mut s1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        for g in 0..128usize {
            let vd0 = vdupq_n_f32(bf16_to_f32(cb[256 + g]));
            let vd1 = vdupq_n_f32(bf16_to_f32(cb[384 + g]));
            for off in [0usize, 8] {
                let i = g * 16 + off;
                let (o0, o1) = bf16x8_to_f32(vld1q_u16(pob.add(i)));
                let mut x0 = vfmaq_f32(
                    vld1q_f32(pxb.add(i)),
                    vaddq_f32(vld1q_f32(pb0.add(i)), vd0),
                    o0,
                );
                let mut x1 = vfmaq_f32(
                    vld1q_f32(pxb.add(i + 4)),
                    vaddq_f32(vld1q_f32(pb0.add(i + 4)), vd0),
                    o1,
                );
                if let Some(ps) = op {
                    let (p0, p1) = bf16x8_to_f32(vld1q_u16(ps.as_ptr().add(i)));
                    let pb1 = b1.as_ptr();
                    x0 = vfmaq_f32(x0, vaddq_f32(vld1q_f32(pb1.add(i)), vd1), p0);
                    x1 = vfmaq_f32(x1, vaddq_f32(vld1q_f32(pb1.add(i + 4)), vd1), p1);
                }
                vst1q_f32(pxb.add(i), x0);
                vst1q_f32(pxb.add(i + 4), x1);
                s0 = vfmaq_f32(s0, x0, x0);
                s1 = vfmaq_f32(s1, x1, x1);
            }
        }
        vaddvq_f32(vaddq_f32(s0, s1))
    }
}
