//! DeepSeek-V4.1-Flash CPU math for mHC, RoPE, router, Engram.

use super::weights::Ds41Config;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use tessera_ax8860::qwen4::bpe::byte_tables;
use tessera_ax8860::qwen4::gguf::{f32_to_fp8, fp8_to_f32, quant_fp4};
use tessera_ax8860::qwen4::math::sigmoid;

/// BOS-spine expert guard table for DeepSeek-V4.1-Flash-1214.
pub(crate) const DS41_1214_GUARD: &[(usize, &[usize])] = &[
    (15, &[355]),
    (16, &[3]),
    (18, &[147]),
    (20, &[180]),
    (21, &[320]),
    (22, &[121]),
    (23, &[268]),
    (24, &[339]),
    (25, &[244]),
    (26, &[170]),
    (27, &[223]),
    (28, &[7]),
    (29, &[18, 243]),
    (30, &[50]),
    (31, &[370]),
    (33, &[332]),
    (34, &[344]),
    (35, &[282, 316, 364]),
    (37, &[290]),
];

/// Computes `RMSNorm(x) * w` into `out` in FP32.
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn hc_mixes_from_raw(
    mixes: &[f32],
    hc_scale: &[f32; 3],
    hc_base: &[f32],
    hc_mult: usize,
    sinkhorn_iters: usize,
    hc_eps: f32,
    pre: &mut [f32],
    post: &mut [f32],
    comb: &mut [f32],
) {
    for j in 0..hc_mult {
        pre[j] = sigmoid(mixes[j] * hc_scale[0] + hc_base[j]) + hc_eps;
        post[j] = 2.0 * sigmoid(mixes[hc_mult + j] * hc_scale[1] + hc_base[hc_mult + j]);
    }
    for j in 0..hc_mult {
        let mut mx = f32::NEG_INFINITY;
        for k in 0..hc_mult {
            let idx = 2 * hc_mult + j * hc_mult + k;
            let v = mixes[idx] * hc_scale[2] + hc_base[idx];
            comb[j * hc_mult + k] = v;
            mx = mx.max(v);
        }
        let mut rsum = 0.0f32;
        for k in 0..hc_mult {
            let e = tessera_ax8860::qwen4::math::fast_exp(comb[j * hc_mult + k] - mx);
            comb[j * hc_mult + k] = e;
            rsum += e;
        }
        let inv = rsum.recip();
        for k in 0..hc_mult {
            comb[j * hc_mult + k] = comb[j * hc_mult + k] * inv + hc_eps;
        }
    }
    // First column normalization + remaining (sinkhorn_iters - 1) row/col passes.
    for k in 0..hc_mult {
        let mut csum = 0.0f32;
        for j in 0..hc_mult {
            csum += comb[j * hc_mult + k];
        }
        let inv = (csum + hc_eps).recip();
        for j in 0..hc_mult {
            comb[j * hc_mult + k] *= inv;
        }
    }
    for _ in 1..sinkhorn_iters {
        for j in 0..hc_mult {
            let mut rsum = 0.0f32;
            for k in 0..hc_mult {
                rsum += comb[j * hc_mult + k];
            }
            let inv = (rsum + hc_eps).recip();
            for k in 0..hc_mult {
                comb[j * hc_mult + k] *= inv;
            }
        }
        for k in 0..hc_mult {
            let mut csum = 0.0f32;
            for j in 0..hc_mult {
                csum += comb[j * hc_mult + k];
            }
            let inv = (csum + hc_eps).recip();
            for j in 0..hc_mult {
                comb[j * hc_mult + k] *= inv;
            }
        }
    }
}

/// Precomputed rotary `(cos, sin)` table with `max_pos * (dim / 2)` entries.
pub(crate) struct RopeTable {
    pub half: usize,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

impl RopeTable {
    pub fn build(
        dim: usize,
        max_pos: usize,
        original_seq_len: usize,
        base: f32,
        factor: f32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> Self {
        let half = dim / 2;
        let mut freqs = vec![0.0f32; half];
        let corr = |rot: f32| {
            (dim as f32) * ((original_seq_len as f32) / (rot * std::f32::consts::TAU)).ln()
                / (2.0 * base.ln())
        };
        let (low, high) = if original_seq_len > 0 {
            (
                corr(beta_fast).floor().max(0.0),
                corr(beta_slow).ceil().min((dim - 1) as f32),
            )
        } else {
            (0.0, 1.0)
        };
        let denom = (high - low).max(1e-3);
        for (i, slot) in freqs.iter_mut().enumerate() {
            let mut f = 1.0f32 / base.powf((2 * i) as f32 / dim as f32);
            if original_seq_len > 0 {
                let ramp = ((i as f32 - low) / denom).clamp(0.0, 1.0);
                let smooth = 1.0 - ramp;
                f = (f / factor) * (1.0 - smooth) + f * smooth;
            }
            *slot = f;
        }
        let mut cos = Vec::with_capacity(max_pos * half);
        let mut sin = Vec::with_capacity(max_pos * half);
        for p in 0..max_pos {
            for &f in &freqs {
                let ang = (p as f64) * (f as f64);
                let (s, c) = ang.sin_cos();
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

/// Applies interleaved complex RoPE to tail slice (`inverse` conjugates rotation).
#[inline]
pub(crate) fn apply_rope_interleaved(tail: &mut [f32], cos: &[f32], sin: &[f32], inverse: bool) {
    let half = cos.len();
    for j in 0..half {
        let a = tail[2 * j];
        let b = tail[2 * j + 1];
        let c = cos[j];
        let s = if inverse { -sin[j] } else { sin[j] };
        tail[2 * j] = a * c - b * s;
        tail[2 * j + 1] = a * s + b * c;
    }
}

#[inline]
fn ceil_pow2(x: f32) -> f32 {
    if x <= 0.0 {
        return f32::from_bits(1u32 << 23);
    }
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    let e = (exp + i32::from(mant != 0)).clamp(1, 254) as u32;
    f32::from_bits(e << 23)
}

#[inline]
fn round_fp8_signed(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    sign * fp8_to_f32(f32_to_fp8(x.abs()))
}

/// In-place block-32 E8M0 FP8 quant-dequant matching `kernel.py:act_quant`.
pub(crate) fn quant_fp8_e8m0(x: &mut [f32], block: usize) {
    for chunk in x.chunks_exact_mut(block) {
        let mut amax = 1e-4f32;
        for &v in chunk.iter() {
            amax = amax.max(v.abs());
        }
        let sc = ceil_pow2(amax / 448.0);
        let inv = sc.recip();
        for v in chunk.iter_mut() {
            *v = round_fp8_signed((*v * inv).clamp(-448.0, 448.0)) * sc;
        }
    }
}

/// In-place FP4 quant-dequant (`e4m3_scale`: group-16 E4M3 vs group-32 E8M0).
pub(crate) fn quant_fp4_act(x: &mut [f32], block: usize, e4m3_scale: bool) {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    const FLOOR_E4M3: f32 = 6.0 / 512.0;
    const FLOOR_E8M0: f32 = 6.0 * f32::MIN_POSITIVE;
    for chunk in x.chunks_exact_mut(block) {
        let mut amax = 0.0f32;
        for &v in chunk.iter() {
            amax = amax.max(v.abs());
        }
        let sc = if e4m3_scale {
            fp8_to_f32(f32_to_fp8(amax.max(FLOOR_E4M3) / 6.0))
        } else {
            ceil_pow2(amax.max(FLOOR_E8M0) / 6.0)
        };
        let inv = sc.recip();
        for v in chunk.iter_mut() {
            let code = quant_fp4((*v * inv).clamp(-6.0, 6.0));
            *v = LUT[(code & 0xf) as usize] * sc;
        }
    }
}

/// Level-1 candidate block filter matching `model.py:select_candidate_blocks`.
pub(crate) fn select_cand_blocks(
    logits: &[f32],
    compress_len: usize,
    topk_blocks: usize,
    block_size: usize,
) -> Vec<bool> {
    let width = logits.len();
    if width == 0 || block_size == 0 {
        return vec![false; width];
    }
    let num_blocks = width.div_ceil(block_size);
    let mut bscores = vec![f32::NEG_INFINITY; num_blocks];
    for (b, slot) in bscores.iter_mut().enumerate() {
        let mut mx = f32::NEG_INFINITY;
        let hi = ((b + 1) * block_size).min(width);
        for &val in &logits[(b * block_size)..hi] {
            mx = mx.max(val);
        }
        *slot = mx;
    }
    if compress_len > 0 {
        let last = (compress_len - 1) / block_size;
        if last < num_blocks {
            bscores[last] = f32::INFINITY;
        }
    }
    let mut order: Vec<usize> = (0..num_blocks).collect();
    let k = topk_blocks.min(num_blocks);
    order.select_nth_unstable_by(k.saturating_sub(1), |&a, &b| {
        bscores[b].total_cmp(&bscores[a])
    });
    let mut keep = vec![false; width];
    for &b in &order[..k] {
        if bscores[b] > f32::NEG_INFINITY {
            let hi = ((b + 1) * block_size).min(width);
            for slot in &mut keep[(b * block_size)..hi] {
                *slot = true;
            }
        }
    }
    keep
}

/// Stateful Engram n-gram hasher matching `inference/engram.py`.
pub(crate) struct NgramHasher {
    pub layer_ids: Vec<usize>,
    pub max_ngram: usize,
    pub n_heads: usize,
    pub pad_id: i64,
    pub token_map: Vec<i64>,
    pub multipliers: Vec<Vec<i64>>,
    pub primes: Vec<Vec<i64>>,
    pub offsets: Vec<Vec<i64>>,
    pub history: Vec<i64>,
}

impl NgramHasher {
    pub fn build(cfg: &Ds41Config, token_map: Option<Vec<i64>>) -> Result<Self, String> {
        let n_layers = cfg.engram_layer_ids.len();
        let n_ngrams = cfg.engram_max_ngram_size.saturating_sub(1);
        let mut seen = HashSet::new();
        let mut primes = Vec::with_capacity(n_layers);
        let mut offsets = Vec::with_capacity(n_layers);
        let mut multipliers = Vec::with_capacity(n_layers);
        for (li, &layer_id) in cfg.engram_layer_ids.iter().enumerate() {
            let mut lp = Vec::with_capacity(n_ngrams * cfg.engram_n_heads);
            let mut lo = Vec::with_capacity(n_ngrams * cfg.engram_n_heads);
            let mut off = 0i64;
            for _ in 0..n_ngrams {
                let mut cur = cfg.engram_vocab_size.saturating_sub(1);
                for _ in 0..cfg.engram_n_heads {
                    cur += 1;
                    while !is_prime(cur) || !seen.insert(cur) {
                        cur += 1;
                    }
                    lo.push(off);
                    lp.push(cur as i64);
                    off += cur as i64;
                }
            }
            if let Some(&want) = cfg.engram_num_embeddings.get(li)
                && off as u64 != want
            {
                return Err(format!("engram L{layer_id} prime sum {off} != {want}"));
            }
            primes.push(lp);
            offsets.push(lo);
            multipliers.push(pcg64_odd_mult(
                10_007 * layer_id as u64,
                cfg.engram_max_ngram_size,
                cfg.engram_compressed_vocab as i64,
            ));
        }
        let tmap = token_map.unwrap_or_else(|| (0..cfg.vocab_size as i64).collect());
        let pad_id = *tmap
            .get(cfg.engram_pad_id as usize)
            .unwrap_or(&(cfg.engram_pad_id as i64));
        Ok(Self {
            layer_ids: cfg.engram_layer_ids.clone(),
            max_ngram: cfg.engram_max_ngram_size,
            n_heads: cfg.engram_n_heads,
            pad_id,
            token_map: tmap,
            multipliers,
            primes,
            offsets,
            history: Vec::new(),
        })
    }

    pub fn reset(&mut self) {
        self.history.clear();
    }

    pub fn len(&self) -> usize {
        self.history.len()
    }

    pub fn truncate(&mut self, len: usize) {
        self.history.truncate(len);
    }

    /// Appends `token_id` and returns `[layer_slot][n_hash_cols]` hash row IDs.
    pub fn push_token(&mut self, token_id: u32) -> Vec<Vec<u64>> {
        let comp = self
            .token_map
            .get(token_id as usize)
            .copied()
            .unwrap_or(self.pad_id);
        self.history.push(comp);
        let pos = self.history.len() - 1;
        let mut window = vec![self.pad_id; self.max_ngram];
        let mut blocked = false;
        for (shift, slot) in window.iter_mut().enumerate() {
            if pos < shift {
                blocked = true;
            } else {
                let tok = self.history[pos - shift];
                if tok < 0 {
                    blocked = true;
                } else if !blocked {
                    *slot = tok;
                }
            }
        }
        let n_ngrams = self.max_ngram.saturating_sub(1);
        let mut out = Vec::with_capacity(self.layer_ids.len());
        for li in 0..self.layer_ids.len() {
            let mult = &self.multipliers[li];
            let lp = &self.primes[li];
            let lo = &self.offsets[li];
            let mut rolling = window[0].wrapping_mul(mult[0]);
            let mut row = Vec::with_capacity(n_ngrams * self.n_heads);
            for i in 1..self.max_ngram {
                rolling ^= window[i].wrapping_mul(mult[i]);
                let base = (i - 1) * self.n_heads;
                for h in 0..self.n_heads {
                    let p = lp[base + h];
                    let rem = rolling.rem_euclid(p);
                    row.push((rem + lo[base + h]) as u64);
                }
            }
            out.push(row);
        }
        out
    }
}

/// Builds compressed Engram token map from HF `tokenizer.json` vocab.
pub(crate) fn build_token_map(tok_json: &str, vocab_size: usize) -> Result<Vec<i64>, String> {
    let root: Value = serde_json::from_str(tok_json).map_err(|e| format!("tokenizer json: {e}"))?;
    let (_, c2b) = byte_tables();
    let mut id_to_tok = vec![String::new(); vocab_size];
    let mut is_special = vec![false; vocab_size];
    if let Some(vocab) = root["model"]["vocab"].as_object() {
        for (tok, id) in vocab {
            if let Some(idx) = id.as_u64()
                && (idx as usize) < vocab_size
            {
                id_to_tok[idx as usize] = tok.clone();
            }
        }
    }
    if let Some(added) = root["added_tokens"].as_array() {
        for item in added {
            if let (Some(idx), Some(tok)) = (item["id"].as_u64(), item["content"].as_str())
                && (idx as usize) < vocab_size
            {
                id_to_tok[idx as usize] = tok.to_string();
                is_special[idx as usize] = item["special"].as_bool().unwrap_or(false);
            }
        }
    }
    let mut key_to_id: HashMap<String, i64> = HashMap::new();
    let mut map = vec![0i64; vocab_size];
    for (tid, raw) in id_to_tok.iter().enumerate() {
        let key = if is_special[tid] {
            let norm = normalize_ascii_space(raw);
            if norm.is_empty() { raw.clone() } else { norm }
        } else {
            let mut bytes = Vec::with_capacity(raw.len());
            let mut all_mapped = true;
            for ch in raw.chars() {
                if let Some(&b) = c2b.get(&ch) {
                    bytes.push(b);
                } else {
                    all_mapped = false;
                    break;
                }
            }
            if all_mapped {
                match String::from_utf8(bytes) {
                    Ok(decoded) if !decoded.contains('\u{fffd}') => {
                        let norm = normalize_ascii_space(&decoded);
                        if norm.is_empty() { decoded } else { norm }
                    }
                    _ => raw.clone(),
                }
            } else {
                let norm = normalize_ascii_space(raw);
                if norm.is_empty() { raw.clone() } else { norm }
            }
        };
        let next = key_to_id.len() as i64;
        let cid = *key_to_id.entry(key).or_insert(next);
        map[tid] = cid;
    }
    Ok(map)
}

fn normalize_ascii_space(s: &str) -> String {
    let low = s.to_lowercase();
    let mut out = String::with_capacity(low.len());
    let mut prev_sp = false;
    for ch in low.chars() {
        if matches!(ch, ' ' | '\t' | '\r' | '\n') {
            if !prev_sp {
                out.push(' ');
                prev_sp = true;
            }
        } else {
            out.push(ch);
            prev_sp = false;
        }
    }
    if out == " " {
        return out;
    }
    out.trim().to_string()
}

fn is_prime(n: u64) -> bool {
    if n < 4 {
        return n >= 2;
    }
    if n.is_multiple_of(2) || n.is_multiple_of(3) {
        return false;
    }
    let mut d = 5u64;
    while d * d <= n {
        if n.is_multiple_of(d) || n.is_multiple_of(d + 2) {
            return false;
        }
        d += 6;
    }
    true
}

struct Pcg64 {
    state: u128,
    inc: u128,
}

impl Pcg64 {
    const MULT: u128 = (2_549_297_995_355_413_924_u128 << 64) | 4_865_540_595_714_422_341_u128;

    fn from_seed(seed: u64) -> Self {
        let mut pool = Self::seed_pool(seed);
        let words = Self::expand_words(&mut pool);
        let w64 = |k: usize| u64::from(words[2 * k]) | (u64::from(words[2 * k + 1]) << 32);
        let init_st = (u128::from(w64(0)) << 64) | u128::from(w64(1));
        let init_sq = (u128::from(w64(2)) << 64) | u128::from(w64(3));
        let inc = (init_sq << 1) | 1;
        let state = inc
            .wrapping_add(init_st)
            .wrapping_mul(Self::MULT)
            .wrapping_add(inc);
        Self { state, inc }
    }

    fn seed_pool(seed: u64) -> [u32; 4] {
        let ent = [seed as u32, (seed >> 32) as u32];
        let n_ent = usize::from(ent[1] != 0) + 1;
        let mut pool = [0u32; 4];
        let mut hc = 0x43b0_d7e5_u32;
        for (i, slot) in pool.iter_mut().enumerate() {
            let v = if i < n_ent { ent[i] } else { 0 };
            *slot = Self::hashmix(v, &mut hc);
        }
        for i in 0..4 {
            for j in 0..4 {
                if i != j {
                    let m = Self::hashmix(pool[i], &mut hc);
                    let r = 0xca01_f9dd_u32
                        .wrapping_mul(pool[j])
                        .wrapping_sub(0x4973_f715_u32.wrapping_mul(m));
                    pool[j] = r ^ (r >> 16);
                }
            }
        }
        pool
    }

    fn hashmix(mut v: u32, hc: &mut u32) -> u32 {
        v ^= *hc;
        *hc = hc.wrapping_mul(0x931e_8875);
        v = v.wrapping_mul(*hc);
        v ^ (v >> 16)
    }

    fn expand_words(pool: &mut [u32; 4]) -> [u32; 8] {
        let mut words = [0u32; 8];
        let mut hc = 0x8b51_f9dd_u32;
        for (i, w) in words.iter_mut().enumerate() {
            let mut v = pool[i & 3] ^ hc;
            hc = hc.wrapping_mul(0x58f3_8ded);
            v = v.wrapping_mul(hc);
            *w = v ^ (v >> 16);
        }
        words
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_mul(Self::MULT).wrapping_add(self.inc);
        let x = ((self.state >> 64) as u64) ^ (self.state as u64);
        x.rotate_right((self.state >> 122) as u32)
    }
}

/// NumPy PCG64 odd multipliers matching `inference/engram.py`.
pub(crate) fn pcg64_odd_mult(seed: u64, count: usize, vocab_size: i64) -> Vec<i64> {
    let mut rng_st = Pcg64::from_seed(seed);
    let half_bound = (i64::MAX / vocab_size.max(1) / 2).max(1) as u64;
    let rng = half_bound - 1;
    let span = u128::from(rng) + 1;
    let thresh = (0u64.wrapping_sub(rng + 1)) % (rng + 1);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut m = u128::from(rng_st.next_u64()) * span;
        if (m as u64) < rng {
            while (m as u64) < thresh {
                m = u128::from(rng_st.next_u64()) * span;
            }
        }
        out.push(((m >> 64) as i64) * 2 + 1);
    }
    out
}

/// Accumulates BF16 rows into FP32 buffers in parallel.
#[cfg(feature = "ax8860")]
pub(crate) fn accum_bf16_par(
    pool: &tessera_ax8860::qwen4::pool::ThreadPool,
    src: &[u16],
    dst: &mut [Vec<f32>],
    n: usize,
    dim: usize,
) {
    use tessera_ax8860::qwen4::math::axpy_bf16;
    if n <= 1 {
        axpy_bf16(&mut dst[0], &src[..dim], 1.0);
        return;
    }
    let sp = src.as_ptr() as usize;
    let dp = dst.as_mut_ptr() as usize;
    pool.parallel_n(n.min(12), |tid, nt| {
        for b in (tid..n).step_by(nt) {
            let s = unsafe { std::slice::from_raw_parts((sp as *const u16).add(b * dim), dim) };
            let d = unsafe { &mut *(dp as *mut Vec<f32>).add(b) };
            axpy_bf16(d, s, 1.0);
        }
    });
}

/// Converts FP32 rows back to BF16 in parallel.
#[cfg(feature = "ax8860")]
pub(crate) fn store_bf16_par(
    pool: &tessera_ax8860::qwen4::pool::ThreadPool,
    src: &[Vec<f32>],
    dst: &mut [u16],
    n: usize,
    dim: usize,
) {
    use tessera_ax8860::qwen4::math::f32_to_bf16_slice;
    if n <= 1 {
        f32_to_bf16_slice(&src[0], &mut dst[..dim]);
        return;
    }
    let sp = src.as_ptr() as usize;
    let dp = dst.as_mut_ptr() as usize;
    pool.parallel_n(n.min(12), |tid, nt| {
        for b in (tid..n).step_by(nt) {
            let s = unsafe { &*(sp as *const Vec<f32>).add(b) };
            let d = unsafe { std::slice::from_raw_parts_mut((dp as *mut u16).add(b * dim), dim) };
            f32_to_bf16_slice(s, d);
        }
    });
}
