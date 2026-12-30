//! Portable math, cache barriers, and NEON/ASIMDHP dispatchers.

use super::gguf::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
#[cfg(target_arch = "aarch64")]
use super::{attend_neon, neon};

#[inline(always)]
pub(crate) fn dsb_sy() {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

#[inline]
unsafe fn cache_range(ptr: *const u8, len: usize, inval: bool) {
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    unsafe {
        let mut p = (ptr as usize) & !63usize;
        let end = (ptr as usize) + len;
        while p < end {
            if inval {
                core::arch::asm!("dc civac, {p}", p = in(reg) p, options(nostack, preserves_flags));
            } else {
                core::arch::asm!("dc cvac, {p}", p = in(reg) p, options(nostack, preserves_flags));
            }
            p += 64;
        }
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
    let _ = (ptr, len, inval);
}

/// Cleans CPU cache lines to PoC on Linux aarch64.
#[inline]
pub(crate) unsafe fn flush_range(ptr: *const u8, len: usize) {
    unsafe { cache_range(ptr, len, false) }
}

/// Cleans and invalidates CPU cache lines on Linux aarch64.
#[inline]
pub(crate) unsafe fn inval_range(ptr: *const u8, len: usize) {
    unsafe { cache_range(ptr, len, true) }
}

#[inline(always)]
pub(crate) fn fast_exp(x: f32) -> f32 {
    let xc = x.clamp(-87.3, 88.7);
    let n = (xc * std::f32::consts::LOG2_E).round();
    let f = xc - n * std::f32::consts::LN_2;
    let p =
        1.0 + f * (1.0 + f * (0.5 + f * (0.166_666_67 + f * (0.041_666_668 + f * 0.008_333_334))));
    p * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

#[inline(always)]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + fast_exp(-x))
}

#[inline(always)]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + fast_exp(-x))
}

#[inline(always)]
pub(crate) fn signed_sqrt(x: f32) -> f32 {
    match x == 0.0 {
        true => 0.0,
        false => x.signum() * x.abs().max(1e-6).sqrt(),
    }
}

#[inline(always)]
pub(crate) fn apply_rope(head: &mut [f32], cos_t: &[f32], sin_t: &[f32]) {
    let half = cos_t.len();
    for j in 0..half {
        let (a, b, c, s) = (head[j], head[j + half], cos_t[j], sin_t[j]);
        head[j] = a * c - b * s;
        head[j + half] = a * s + b * c;
    }
}

#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::dot_f32(a, b) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut s = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            s += x * y;
        }
        s
    }
}

#[inline]
pub(crate) fn axpy_bf16(dst: &mut [f32], src: &[u16], alpha: f32) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::axpy_bf16(dst, src, alpha);
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += alpha * bf16_to_f32(s);
    }
}

#[inline]
pub(crate) fn axpy_sumsq(dst: &mut [f32], src: &[u16], alpha: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::axpy_sumsq(dst, src, alpha) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut ss = 0.0f32;
        for (d, &u) in dst.iter_mut().zip(src.iter()) {
            *d += alpha * bf16_to_f32(u);
            ss += *d * *d;
        }
        ss
    }
}

#[inline]
pub(crate) fn dot_bf16_f32(w: &[u16], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::dot_bf16_f32(w, x) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut s = 0.0f32;
        for (&wb, &v) in w.iter().zip(x.iter()) {
            s += bf16_to_f32(wb) * v;
        }
        s
    }
}

#[inline]
pub(crate) fn dot_bf16(a: &[u16], b: &[u16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::dot_bf16(a, b) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut s = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            s += bf16_to_f32(x) * bf16_to_f32(y);
        }
        s
    }
}

#[inline]
pub(crate) fn bf16_to_f32_slice(src: &[u16], dst: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::bf16_to_f32_slice(src, dst);
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = bf16_to_f32(s);
    }
}

#[inline]
pub(crate) fn f32_to_bf16_slice(src: &[f32], dst: &mut [u16]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::f32_to_bf16_slice(src, dst);
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f32_to_bf16(s);
    }
}

#[inline]
pub(crate) fn bf16_to_f16_slice(src: &[u16], dst: &mut [u16]) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("fp16") {
        unsafe {
            neon::bf16_to_f16_slice(src, dst);
        }
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f32_to_f16(bf16_to_f32(s));
    }
}

#[inline]
pub(crate) fn norm_to_bf16(x: &[f32], w: &[f32], inv_rms: f32, out: &mut [u16]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::norm_to_bf16(x, w, inv_rms, out);
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..x.len() {
        out[i] = f32_to_bf16(x[i] * inv_rms * w[i]);
    }
}

#[inline]
pub(crate) fn norm_f32_bf16(
    x: &[f32],
    w: &[f32],
    inv_rms: f32,
    out_f: &mut [f32],
    out_b: &mut [u16],
) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::norm_f32_bf16(x, w, inv_rms, out_f, out_b);
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..x.len() {
        let v = x[i] * inv_rms * w[i];
        out_f[i] = v;
        out_b[i] = f32_to_bf16(v);
    }
}

#[inline]
pub(crate) fn sum_4core_scores(
    raw: &[u16],
    stride: usize,
    start: usize,
    count: usize,
    scale: f32,
    out: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::sum_4core_scores(raw, stride, start, count, scale, out);
    }
    #[cfg(not(target_arch = "aarch64"))]
    for r in 0..count {
        out[r] = (bf16_to_f32(raw[start + r])
            + bf16_to_f32(raw[stride + start + r])
            + bf16_to_f32(raw[2 * stride + start + r])
            + bf16_to_f32(raw[3 * stride + start + r]))
            * scale;
    }
}

fn rms_rope_scalar(
    src: &[u16],
    norm_w: &[f32],
    cos_t: &[f32],
    sin_t: &[f32],
    eps: f32,
    out: &mut [u16],
    to_f16: bool,
) {
    let n = src.len();
    let half = cos_t.len();
    let mut ss = 0.0f32;
    for &u in src {
        let v = bf16_to_f32(u);
        ss += v * v;
    }
    let inv = (ss / (n as f32) + eps).sqrt().recip();
    let enc = |v: f32| {
        if to_f16 {
            f32_to_f16(v)
        } else {
            f32_to_bf16(v)
        }
    };
    for j in 0..half {
        let fa = bf16_to_f32(src[j]) * inv * norm_w[j];
        let fb = bf16_to_f32(src[j + half]) * inv * norm_w[j + half];
        out[j] = enc(fa * cos_t[j] - fb * sin_t[j]);
        out[j + half] = enc(fa * sin_t[j] + fb * cos_t[j]);
    }
    for k in 2 * half..n {
        out[k] = enc(bf16_to_f32(src[k]) * inv * norm_w[k]);
    }
}

#[inline]
pub(crate) fn rms_rope_bf16(
    src: &[u16],
    norm_w: &[f32],
    cos_t: &[f32],
    sin_t: &[f32],
    eps: f32,
    out: &mut [u16],
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::rms_rope_bf16(src, norm_w, cos_t, sin_t, eps, out) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    rms_rope_scalar(src, norm_w, cos_t, sin_t, eps, out, false);
}

#[inline]
pub(crate) fn rms_rope_f16(
    src: &[u16],
    norm_w: &[f32],
    cos_t: &[f32],
    sin_t: &[f32],
    eps: f32,
    out: &mut [u16],
) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("fp16") {
        unsafe { neon::rms_rope_f16(src, norm_w, cos_t, sin_t, eps, out) };
        return;
    }
    rms_rope_scalar(src, norm_w, cos_t, sin_t, eps, out, true);
}

#[inline]
pub(crate) fn qsa_gate_bf16(out_f16: &[u16], g_bf16: &[u16], dst: &mut [u16]) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("fp16") {
        unsafe { neon::qsa_gate_bf16(out_f16, g_bf16, dst) };
        return;
    }
    for i in 0..out_f16.len() {
        dst[i] = f32_to_bf16(f16_to_f32(out_f16[i]) * sigmoid(bf16_to_f32(g_bf16[i])));
    }
}

#[inline]
pub(crate) fn top8_scores(logits: &[f32]) -> [(usize, f32); 8] {
    let mut top = [(0usize, f32::NEG_INFINITY); 8];
    let (mut min_v, mut min_p) = (f32::NEG_INFINITY, 0usize);
    for (idx, &v) in logits.iter().enumerate() {
        if v > min_v {
            top[min_p] = (idx, v);
            let (mut mv, mut mp) = (top[0].1, 0usize);
            for j in 1..8 {
                if top[j].1 < mv || (top[j].1 == mv && top[j].0 > top[mp].0) {
                    (mv, mp) = (top[j].1, j);
                }
            }
            (min_v, min_p) = (mv, mp);
        }
    }
    for i in 1..8 {
        let cur = top[i];
        let mut j = i;
        while j > 0 && (cur.1 > top[j - 1].1 || (cur.1 == top[j - 1].1 && cur.0 < top[j - 1].0)) {
            top[j] = top[j - 1];
            j -= 1;
        }
        top[j] = cur;
    }
    top
}

#[inline]
pub(crate) fn top16_bf16(logits: &[u16], row_start: usize, slot_top: &mut [(u32, f32); 16]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::top16_bf16(logits, row_start, slot_top) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let (mut min_v, mut min_p) = (slot_top[0].1, 0usize);
        for j in 1..16 {
            if slot_top[j].1 < min_v {
                (min_v, min_p) = (slot_top[j].1, j);
            }
        }
        for (r, &u) in logits.iter().enumerate() {
            let v = bf16_to_f32(u);
            if v > min_v {
                slot_top[min_p] = ((row_start + r) as u32, v);
                let (mut mv, mut mp) = (slot_top[0].1, 0usize);
                for j in 1..16 {
                    if slot_top[j].1 < mv {
                        (mv, mp) = (slot_top[j].1, j);
                    }
                }
                (min_v, min_p) = (mv, mp);
            }
        }
    }
}

#[inline]
pub(crate) fn argmax_bf16(logits: &[u16], row_start: usize, best_id: &mut u32, best_val: &mut f32) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::argmax_bf16(logits, row_start, best_id, best_val) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (r, &u) in logits.iter().enumerate() {
        let v = bf16_to_f32(u);
        if v > *best_val {
            *best_val = v;
            *best_id = (row_start + r) as u32;
        }
    }
}

#[inline]
pub(crate) fn gdn_rankk_shadow(
    col_f16: &mut [u16],
    col_bf16: &mut [u16],
    gamma: f32,
    u: &[f32],
    k_f16: &[[u16; 128]],
) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("fp16") {
        unsafe { neon::gdn_rankk_shadow(col_f16, col_bf16, gamma, u, k_f16) };
        return;
    }
    for d in 0..128 {
        let mut s = f16_to_f32(col_f16[d]) * gamma;
        for m in 0..u.len() {
            s += u[m] * f16_to_f32(k_f16[m][d]);
        }
        col_f16[d] = f32_to_f16(s);
        col_bf16[d] = f32_to_bf16(f16_to_f32(col_f16[d]));
    }
}

#[inline]
pub(crate) fn ple_conv_add(
    gv: &[f32],
    gvn: &[f32],
    cw_last: &[f32],
    prev: &[(&[f32], &[f32])],
    hdst: &mut [f32],
    st_w: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::ple_conv_add(gv, gvn, cw_last, prev, hdst, st_w) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..gv.len() {
        let cur = gvn[i];
        st_w[i] = cur;
        let mut acc = cur * cw_last[i];
        for &(old, cwt) in prev {
            acc += old[i] * cwt[i];
        }
        hdst[i] += gv[i] + silu(acc);
    }
}

#[inline]
pub(crate) fn conv_prep_row(
    xb: &[f32],
    xp: Option<&[f32]>,
    b0: &[f32],
    b1: &[f32],
    cb: &[u16],
    dst: &mut [u16],
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::conv_prep_row(xb, xp, b0, b1, cb, dst) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    for g in 0..128 {
        let d0 = bf16_to_f32(cb[g]);
        let d1 = bf16_to_f32(cb[128 + g]);
        for j in 0..16 {
            let i = g * 16 + j;
            let mut y = (b0[i] + d0) * xb[i];
            if let Some(xs) = xp {
                y += (b1[i] + d1) * xs[i];
            }
            dst[i] = f32_to_bf16(y);
        }
    }
}

#[inline]
pub(crate) fn conv_finish_row(
    ob: &[u16],
    op: Option<&[u16]>,
    b0: &[f32],
    b1: &[f32],
    cb: &[u16],
    xb: &mut [f32],
) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::conv_finish_row(ob, op, b0, b1, cb, xb) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut ss = 0.0f32;
        for g in 0..128 {
            let d0 = bf16_to_f32(cb[256 + g]);
            let d1 = bf16_to_f32(cb[384 + g]);
            for j in 0..16 {
                let i = g * 16 + j;
                let mut x = xb[i] + (b0[i] + d0) * bf16_to_f32(ob[i]);
                if let Some(ps) = op {
                    x += (b1[i] + d1) * bf16_to_f32(ps[i]);
                }
                xb[i] = x;
                ss += x * x;
            }
        }
        ss
    }
}

#[allow(clippy::too_many_arguments)]
fn attend_one_scalar<const HD: usize>(
    q: &[u16; HD],
    k_ctx: &[u16],
    v_ctx: &[u16],
    ctx_begin: usize,
    n_ctx: usize,
    k_blk: &[[u16; HD]],
    v_blk: &[[u16; HD]],
    n_blk: usize,
    picked: Option<&[usize]>,
    scale: f32,
) -> [f32; HD] {
    let n_tot = picked.map_or(n_ctx + n_blk, <[usize]>::len);
    let mut sc = vec![0.0f32; n_tot];
    let mut mx = f32::NEG_INFINITY;
    let dot_k = |k: &[u16]| -> f32 {
        let mut s = 0.0f32;
        for d in 0..HD {
            s += f16_to_f32(q[d]) * f16_to_f32(k[d]);
        }
        s * scale
    };
    if let Some(sel) = picked {
        for (i, &t) in sel.iter().enumerate() {
            let s = dot_k(&k_ctx[t * HD..(t + 1) * HD]);
            mx = mx.max(s);
            sc[i] = s;
        }
    } else {
        for (t, st) in sc.iter_mut().enumerate().take(n_ctx) {
            let p = ctx_begin + t;
            let s = dot_k(&k_ctx[p * HD..(p + 1) * HD]);
            mx = mx.max(s);
            *st = s;
        }
        for j in 0..n_blk {
            let s = dot_k(&k_blk[j]);
            mx = mx.max(s);
            sc[n_ctx + j] = s;
        }
    }
    let mut sum = 0.0f32;
    for v in &mut sc {
        *v = fast_exp(*v - mx);
        sum += *v;
    }
    let inv = sum.recip();
    let mut out = [0.0f32; HD];
    let add_v = |out: &mut [f32; HD], v: &[u16], w: f32| {
        for d in 0..HD {
            out[d] += w * f16_to_f32(v[d]);
        }
    };
    if let Some(sel) = picked {
        for (i, &t) in sel.iter().enumerate() {
            add_v(&mut out, &v_ctx[t * HD..(t + 1) * HD], sc[i] * inv);
        }
    } else {
        for (t, &sv) in sc.iter().enumerate().take(n_ctx) {
            let p = ctx_begin + t;
            add_v(&mut out, &v_ctx[p * HD..(p + 1) * HD], sv * inv);
        }
        for j in 0..n_blk {
            add_v(&mut out, &v_blk[j], sc[n_ctx + j] * inv);
        }
    }
    out
}

#[inline]
pub(crate) fn qsa_attend_4h(
    q: &[[u16; 256]; 4],
    k_c: &[u16],
    v_c: &[u16],
    seq_len: usize,
    picked: Option<&[usize]>,
    scale: f32,
    out: &mut [[u16; 256]; 4],
) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("fp16") {
        unsafe { attend_neon::qsa_attend_4h(q, k_c, v_c, seq_len, picked, scale, out) };
        return;
    }
    for h in 0..4 {
        let o = attend_one_scalar::<256>(&q[h], k_c, v_c, 0, seq_len, &[], &[], 0, picked, scale);
        for d in 0..256 {
            out[h][d] = f32_to_f16(o[d]);
        }
    }
}

#[inline]
pub(crate) fn qsa_attend_tile(
    q: &[[[u16; 256]; 4]],
    n_sub: usize,
    k_c: &[u16],
    v_c: &[u16],
    pos_r0: usize,
    scale: f32,
    out: &mut [[[u16; 256]; 4]],
) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("fp16") {
        unsafe { attend_neon::qsa_attend_tile(q, n_sub, k_c, v_c, pos_r0, scale, out) };
        return;
    }
    for h in 0..q.len() {
        for dr in 0..n_sub {
            let seq = pos_r0 + dr + 1;
            let o = attend_one_scalar::<256>(&q[h][dr], k_c, v_c, 0, seq, &[], &[], 0, None, scale);
            for d in 0..256 {
                out[h][dr][d] = f32_to_f16(o[d]);
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dflash_attend_4h(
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
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("fp16") {
        unsafe {
            attend_neon::dflash_attend_4h(
                q, ctx_k, ctx_v, ctx_begin, n_ctx, blk_k, blk_v, n_blk, scale, out,
            );
        }
        return;
    }
    for h in 0..4 {
        let o = attend_one_scalar::<128>(
            &q[h], ctx_k, ctx_v, ctx_begin, n_ctx, blk_k, blk_v, n_blk, None, scale,
        );
        for d in 0..128 {
            out[h * 128 + d] = f32_to_bf16(o[d]);
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dflash_attend_tile(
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
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("fp16") {
        unsafe {
            attend_neon::dflash_attend_tile(q, r0, ctx_k, ctx_v, n_ctx, blk_k, blk_v, scale, out)
        };
        return;
    }
    for h in 0..2 {
        for dr in 0..4 {
            let o = attend_one_scalar::<128>(
                &q[h][dr],
                ctx_k,
                ctx_v,
                0,
                n_ctx,
                blk_k,
                blk_v,
                r0 + dr + 1,
                None,
                scale,
            );
            for d in 0..128 {
                out[h][dr][d] = f32_to_bf16(o[d]);
            }
        }
    }
}
