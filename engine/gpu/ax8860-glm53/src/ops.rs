//! Exact GLM-5.3 CPU math: RMSNorm, LayerNorm, RoPE, sparse indexer.

use tessera_ax8860::qwen4::gguf::f32_to_bf16;
use tessera_ax8860::qwen4::math::{
    axpy_bf16, bf16_to_f32_slice, dot_bf16_f32, dot_f32, fast_exp, sigmoid,
};
use tessera_ax8860::qwen4::pool::ThreadPool;

#[cfg(any(test, feature = "ax8860"))]
/// Computes `RMSNorm(x) * w` in FP32.
pub(crate) fn rms_norm_f32(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = (ss / x.len() as f32 + eps).sqrt().recip();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

/// Computes centered affine `LayerNorm(x) * w + b` in FP32.
pub(crate) fn layer_norm_f32(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len() as f32;
    let mut mean = 0.0f32;
    for &v in x {
        mean += v;
    }
    mean /= n;
    let mut var = 0.0f32;
    for &v in x {
        let d = v - mean;
        var += d * d;
    }
    let inv = (var / n + eps).sqrt().recip();
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

/// Precomputed rotary `(cos, sin)` table for GLM-5.3 (`dim=64`, `theta=8e6`).
pub(crate) struct Glm53Rope {
    pub half: usize,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

impl Glm53Rope {
    pub fn build(dim: usize, max_pos: usize, theta: f32) -> Self {
        let half = dim / 2;
        let mut freqs = vec![0.0f64; half];
        for (i, slot) in freqs.iter_mut().enumerate() {
            *slot = 1.0 / f64::from(theta).powf((2 * i) as f64 / dim as f64);
        }
        let mut cos = Vec::with_capacity(max_pos * half);
        let mut sin = Vec::with_capacity(max_pos * half);
        for p in 0..max_pos {
            for &f in &freqs {
                let (s, c) = ((p as f64) * f).sin_cos();
                cos.push(c as f32);
                sin.push(s as f32);
            }
        }
        Self { half, cos, sin }
    }

    #[inline]
    pub fn slice(&self, pos: usize) -> (&[f32], &[f32]) {
        let off = pos * self.half;
        (
            &self.cos[off..off + self.half],
            &self.sin[off..off + self.half],
        )
    }
}

/// Applies adjacent-pair (interleaved) RoPE in-place.
#[inline]
pub(crate) fn apply_rope_interleaved(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    for i in 0..cos.len() {
        let a = x[2 * i];
        let b = x[2 * i + 1];
        x[2 * i] = a * cos[i] - b * sin[i];
        x[2 * i + 1] = a * sin[i] + b * cos[i];
    }
}

/// Applies split-half RoPE in-place.
#[inline]
pub(crate) fn apply_rope_halves(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    for i in 0..half {
        let a = x[i];
        let b = x[i + half];
        x[i] = a * cos[i] - b * sin[i];
        x[i + half] = a * sin[i] + b * cos[i];
    }
}

/// Applies RoPE to the leading `2 * cos.len()` channels.
#[inline]
pub(crate) fn apply_rope_prefix(x: &mut [f32], cos: &[f32], sin: &[f32], interleaved: bool) {
    let rope_dim = cos.len() * 2;
    if interleaved {
        apply_rope_interleaved(&mut x[..rope_dim], cos, sin);
    } else {
        apply_rope_halves(&mut x[..rope_dim], cos, sin);
    }
}

/// Multi-threaded NEON GLM-5.3 MoE router across `pool`.
pub(crate) fn route_glm53_par(
    pool: &ThreadPool,
    x: &[f32],
    router_w: &[f32],
    bias: &[f32],
    n_experts: usize,
    top_k: usize,
    route_scale: f32,
) -> (Vec<usize>, Vec<f32>) {
    let dim = x.len();
    let mut scores = vec![0.0f32; n_experts];
    let sc_ptr = scores.as_mut_ptr() as usize;
    pool.parallel(|tid, nt| {
        let e0 = tid * n_experts / nt;
        let e1 = (tid + 1) * n_experts / nt;
        for e in e0..e1 {
            let s = sigmoid(dot_f32(x, &router_w[e * dim..(e + 1) * dim]));
            unsafe {
                *(sc_ptr as *mut f32).add(e) = s;
            }
        }
    });
    route_select(&scores, bias, top_k, route_scale)
}

fn route_select(
    scores: &[f32],
    bias: &[f32],
    top_k: usize,
    route_scale: f32,
) -> (Vec<usize>, Vec<f32>) {
    let n_experts = scores.len();
    let mut pick = Vec::with_capacity(n_experts);
    for e in 0..n_experts {
        pick.push((scores[e] + bias[e], e));
    }
    let k = top_k.min(n_experts);
    pick.select_nth_unstable_by(k.saturating_sub(1), |a, b| b.0.total_cmp(&a.0));
    pick.truncate(k);
    pick.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let mut ids = Vec::with_capacity(k);
    let mut wts = Vec::with_capacity(k);
    let mut sum = 0.0f32;
    for &(_, e) in &pick {
        ids.push(e);
        wts.push(scores[e]);
        sum += scores[e];
    }
    let scale = if sum > 0.0 { route_scale / sum } else { 0.0 };
    for w in &mut wts {
        *w *= scale;
    }
    (ids, wts)
}

/// Updates the indexer K cache at `pos` and selects.
#[allow(clippy::too_many_arguments)]
pub(crate) fn indexer_step(
    pool: &ThreadPool,
    h_norm: &[f32],
    q_idx_bf16: &[u16],
    wk: &[f32],
    k_norm: &[f32],
    k_bias: &[f32],
    weights_proj: &[f32],
    idx_k_cache: &mut [f32],
    pos: usize,
    idx_heads: usize,
    idx_dim: usize,
    keep: usize,
    eps: f32,
    rope_cos: &[f32],
    rope_sin: &[f32],
    rope_interleave: bool,
) -> Option<Vec<usize>> {
    let dim = h_norm.len();
    let mut k_raw = vec![0.0f32; idx_dim];
    let kr_ptr = k_raw.as_mut_ptr() as usize;
    pool.parallel(|tid, nt| {
        let r0 = tid * idx_dim / nt;
        let r1 = (tid + 1) * idx_dim / nt;
        for r in r0..r1 {
            let v = dot_f32(h_norm, &wk[r * dim..(r + 1) * dim]);
            unsafe {
                *(kr_ptr as *mut f32).add(r) = v;
            }
        }
    });
    let k_dst = &mut idx_k_cache[pos * idx_dim..(pos + 1) * idx_dim];
    layer_norm_f32(&k_raw, k_norm, k_bias, eps, k_dst);
    apply_rope_prefix(k_dst, rope_cos, rope_sin, rope_interleave);

    let seq_len = pos + 1;
    if seq_len <= keep {
        return None;
    }

    let mut q_idx = vec![0.0f32; idx_heads * idx_dim];
    bf16_to_f32_slice(&q_idx_bf16[..q_idx.len()], &mut q_idx);
    for ih in 0..idx_heads {
        let qh = &mut q_idx[ih * idx_dim..(ih + 1) * idx_dim];
        apply_rope_prefix(qh, rope_cos, rope_sin, rope_interleave);
    }
    let mut head_w = vec![0.0f32; idx_heads];
    let hw_ptr = head_w.as_mut_ptr() as usize;
    pool.parallel(|tid, nt| {
        let h0 = tid * idx_heads / nt;
        let h1 = (tid + 1) * idx_heads / nt;
        for ih in h0..h1 {
            let v = dot_f32(h_norm, &weights_proj[ih * dim..(ih + 1) * dim]);
            unsafe {
                *(hw_ptr as *mut f32).add(ih) = v;
            }
        }
    });

    let mut scores = vec![0.0f32; seq_len];
    let k_ref: &[f32] = idx_k_cache;
    let q_ref: &[f32] = &q_idx;
    let hw_ref: &[f32] = &head_w;
    let sc_ptr = scores.as_mut_ptr() as usize;
    pool.parallel(|tid, nt| {
        let t0 = tid * seq_len / nt;
        let t1 = (tid + 1) * seq_len / nt;
        for t in t0..t1 {
            let kt = &k_ref[t * idx_dim..(t + 1) * idx_dim];
            let mut sc = 0.0f32;
            for ih in 0..idx_heads {
                let d = dot_f32(&q_ref[ih * idx_dim..(ih + 1) * idx_dim], kt);
                if d > 0.0 {
                    sc += hw_ref[ih] * d;
                }
            }
            unsafe {
                *(sc_ptr as *mut f32).add(t) = sc;
            }
        }
    });

    let mut ranked: Vec<(f32, usize)> = scores.iter().enumerate().map(|(t, &s)| (s, t)).collect();
    ranked.select_nth_unstable_by(keep - 1, |a, b| b.0.total_cmp(&a.0));
    ranked.truncate(keep);
    let mut picked: Vec<usize> = ranked.into_iter().map(|(_, t)| t).collect();
    picked.sort_unstable();
    Some(picked)
}

#[inline]
fn dot_f32_bf16(a: &[f32], b: &[u16]) -> f32 {
    dot_bf16_f32(b, a)
}

/// Exact absorbed MLA decode over `local_heads` heads on one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mla_absorbed_decode(
    pool: &ThreadPool,
    q_bf16: &[u16],
    rope_cos: &[f32],
    rope_sin: &[f32],
    kv_cache: &[u16],
    seq_len: usize,
    active_pos: Option<&[usize]>,
    kv_b_bf16: &[u16],
    local_heads: usize,
    nope: usize,
    rope: usize,
    kv_latent: usize,
    v_head_dim: usize,
    scale: f32,
    out_bf16: &mut [u16],
) {
    let q_head_dim = nope + rope;
    let kv_stride = kv_latent + rope;
    let kv_b_head_stride = (nope + v_head_dim) * kv_latent;
    let out_ptr = out_bf16.as_mut_ptr() as usize;

    pool.parallel(|tid, nt| {
        let h0 = tid * local_heads / nt;
        let h1 = (tid + 1) * local_heads / nt;
        let mut q_nope = vec![0.0f32; nope];
        let mut q_rope = vec![0.0f32; rope];
        let mut q_lat = vec![0.0f32; kv_latent];
        let n_vis = active_pos.map_or(seq_len, <[usize]>::len);
        let mut logits = vec![0.0f32; n_vis];
        let mut ctx_lat = vec![0.0f32; kv_latent];

        for h in h0..h1 {
            let q_src = &q_bf16[h * q_head_dim..(h + 1) * q_head_dim];
            bf16_to_f32_slice(&q_src[..nope], &mut q_nope);
            bf16_to_f32_slice(&q_src[nope..q_head_dim], &mut q_rope);
            apply_rope_interleaved(&mut q_rope, rope_cos, rope_sin);

            // Fold W_UK into q_nope: q_lat[l] = sum_d q_nope[d] *.
            let hb = &kv_b_bf16[h * kv_b_head_stride..(h + 1) * kv_b_head_stride];
            q_lat.fill(0.0);
            for (d, &qv) in q_nope.iter().enumerate() {
                let row = &hb[d * kv_latent..(d + 1) * kv_latent];
                axpy_bf16(&mut q_lat, row, qv);
            }

            let mut max_s = f32::NEG_INFINITY;
            for idx in 0..n_vis {
                let t = active_pos.map_or(idx, |p| p[idx]);
                let kv_row = &kv_cache[t * kv_stride..(t + 1) * kv_stride];
                let s_lat = dot_f32_bf16(&q_lat, &kv_row[..kv_latent]);
                let s_rope = dot_f32_bf16(&q_rope, &kv_row[kv_latent..kv_stride]);
                let s = (s_lat + s_rope) * scale;
                logits[idx] = s;
                if s > max_s {
                    max_s = s;
                }
            }

            let mut sum_e = 0.0f32;
            for slot in &mut logits {
                let e = fast_exp(*slot - max_s);
                *slot = e;
                sum_e += e;
            }
            let inv = sum_e.recip();
            ctx_lat.fill(0.0);
            for idx in 0..n_vis {
                let p = logits[idx] * inv;
                let t = active_pos.map_or(idx, |pos_list| pos_list[idx]);
                let kv_row = &kv_cache[t * kv_stride..t * kv_stride + kv_latent];
                axpy_bf16(&mut ctx_lat, kv_row, p);
            }

            // Project latent context through W_UV: out[v] = dot(ctx_lat, kv_b[h.
            let out_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    (out_ptr as *mut u16).add(h * v_head_dim),
                    v_head_dim,
                )
            };
            for v in 0..v_head_dim {
                let row = &hb[(nope + v) * kv_latent..(nope + v + 1) * kv_latent];
                out_slice[v] = f32_to_bf16(dot_f32_bf16(&ctx_lat, row));
            }
        }
    });
}

/// Rounds an FP32 value to BF16 (RNE).
pub fn to_bf16(v: f32) -> u16 {
    f32_to_bf16(v)
}
