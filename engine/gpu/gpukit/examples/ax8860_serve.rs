//! Pure-Rust OpenAI-compatible HTTP server backed by AX8860P Qwen4-35B.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
const TOKEN_EMBD_OFFSET: u64 = 39_891_066_880;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const TOKEN_EMBD_ROW_BYTES: u64 = 4096;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const TOKEN_EMBD_VOCAB: u64 = 248_320;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const ROPE_POSITIONS: usize = 32_768;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const ROPE_ROW_F32_BYTES: usize = 128;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const ROPE_HALF_BYTES: usize = ROPE_POSITIONS * ROPE_ROW_F32_BYTES;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const BOS_TOKEN_ID: u32 = 248_044;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const EOS_TOKEN_ID: u32 = 248_046;

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct GgufReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
impl<'a> GgufReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        if end > self.buf.len() {
            return None;
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Some(s)
    }

    fn u32_le(&mut self) -> Option<u32> {
        let b: [u8; 4] = self.take(4)?.try_into().ok()?;
        Some(u32::from_le_bytes(b))
    }

    fn u64_le(&mut self) -> Option<u64> {
        let b: [u8; 8] = self.take(8)?.try_into().ok()?;
        Some(u64::from_le_bytes(b))
    }

    fn string(&mut self) -> Option<String> {
        let len = self.u64_le()? as usize;
        let bytes = self.take(len)?;
        Some(String::from_utf8_lossy(bytes).into_owned())
    }

    fn skip_scalar(&mut self, ty: u32) -> Option<()> {
        let n = match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => self.u64_le()? as usize,
            _ => return None,
        };
        self.take(n)?;
        Some(())
    }

    fn skip_value(&mut self, ty: u32) -> Option<()> {
        if ty == 9 {
            let elem_ty = self.u32_le()?;
            let count = self.u64_le()? as usize;
            for _ in 0..count {
                self.skip_value(elem_ty)?;
            }
            Some(())
        } else {
            self.skip_scalar(ty)
        }
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct Vocab {
    tokens: Vec<String>,
    to_id: std::collections::HashMap<String, u32>,
    max_len: usize,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
impl Vocab {
    fn from_gguf(path: &std::path::Path) -> Result<Self, Box<dyn std::error::Error>> {
        use std::collections::HashMap;
        use std::fs::File;
        use std::io::Read;

        let mut file = File::open(path)?;
        let cap = 16usize * 1024 * 1024;
        let mut buf = vec![0u8; cap];
        let mut read = 0usize;
        while read < cap {
            let n = file.read(&mut buf[read..])?;
            if n == 0 {
                break;
            }
            read += n;
        }
        buf.truncate(read);

        let mut r = GgufReader::new(&buf);
        let magic = r.take(4).ok_or("truncated GGUF magic")?;
        if magic != b"GGUF" {
            return Err("invalid GGUF magic".into());
        }
        let _version = r.u32_le().ok_or("truncated GGUF version")?;
        let _n_tensors = r.u64_le().ok_or("truncated GGUF tensor count")?;
        let n_kv = r.u64_le().ok_or("truncated GGUF kv count")?;

        let mut tokens = Vec::new();
        for _ in 0..n_kv {
            let key = r.string().ok_or("truncated GGUF key")?;
            let ty = r.u32_le().ok_or("truncated GGUF type")?;
            if key == "tokenizer.ggml.tokens" && ty == 9 {
                let elem_ty = r.u32_le().ok_or("truncated tokens elem_ty")?;
                let count = r.u64_le().ok_or("truncated tokens count")? as usize;
                if elem_ty == 8 {
                    tokens.reserve(count);
                    for _ in 0..count {
                        tokens.push(r.string().ok_or("truncated token string")?);
                    }
                    break;
                }
            }
            r.skip_value(ty).ok_or("failed skipping GGUF value")?;
        }
        let mut to_id = HashMap::with_capacity(tokens.len());
        let mut max_len = 1usize;
        for (i, t) in tokens.iter().enumerate() {
            to_id.entry(t.clone()).or_insert(i as u32);
            if t.len() <= 64 {
                max_len = max_len.max(t.len());
            }
        }
        Ok(Self {
            tokens,
            to_id,
            max_len,
        })
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        if self.tokens.is_empty() {
            return vec![BOS_TOKEN_ID];
        }
        let norm = text.replace(' ', "\u{0120}").replace('\n', "\u{010a}");
        let mut out = Vec::new();
        let mut pos = 0usize;
        let bytes = norm.as_bytes();
        while pos < bytes.len() {
            let max_end = (pos + self.max_len).min(bytes.len());
            let mut matched = None;
            let mut end = max_end;
            while end > pos {
                if norm.is_char_boundary(end)
                    && let Some(&id) = self.to_id.get(&norm[pos..end])
                {
                    matched = Some((id, end));
                    break;
                }
                end -= 1;
            }
            if let Some((id, next)) = matched {
                out.push(id);
                pos = next;
            } else {
                let mut next = pos + 1;
                while next < bytes.len() && !norm.is_char_boundary(next) {
                    next += 1;
                }
                pos = next;
            }
        }
        if out.is_empty() {
            out.push(BOS_TOKEN_ID);
        }
        out
    }

    fn decode_one(&self, id: u32) -> String {
        let Some(tok) = self.tokens.get(id as usize) else {
            return String::new();
        };
        tok.replace('\u{0120}', " ").replace('\u{010a}', "\n")
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in ids {
            out.push_str(&self.decode_one(id));
        }
        out
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct BankEntry {
    file: String,
    offset: u64,
    bytes: u64,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct CmmPool<'a> {
    ctx: &'a tessera_gpukit::ax8860::Context,
    ptrs: Vec<u64>,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
impl<'a> CmmPool<'a> {
    fn new(ctx: &'a tessera_gpukit::ax8860::Context) -> Self {
        Self {
            ctx,
            ptrs: Vec::new(),
        }
    }

    fn alloc_cached(&mut self, bytes: usize) -> Result<u64, tessera_gpukit::Error> {
        let ptr = self.ctx.alloc_cached(bytes)?;
        self.ptrs.push(ptr);
        Ok(ptr)
    }

    fn alloc_uncached(&mut self, bytes: usize) -> Result<u64, tessera_gpukit::Error> {
        use tessera_gpukit::device::Device;
        let ptr = self.ctx.alloc(bytes)?;
        self.ptrs.push(ptr);
        Ok(ptr)
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
impl Drop for CmmPool<'_> {
    fn drop(&mut self) {
        use tessera_gpukit::device::Device;
        for ptr in self.ptrs.drain(..) {
            self.ctx.free(ptr);
        }
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
const PLE_OFFSET: u64 = 18_130_579_456;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const PLE_ROW_BYTES: u64 = 136;

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct PleConfig {
    heads_per_ngram: usize,
    row_elems: usize,
    multipliers: Vec<i64>,
    offsets: Vec<i64>,
    vocab_sizes: Vec<i64>,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
impl PleConfig {
    fn from_json(path: &std::path::Path) -> Option<Self> {
        let val: serde_json::Value = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
        let ple = val.get("ple").unwrap_or(&val);
        let heads_per_ngram = ple
            .get("heads_per_ngram")
            .and_then(|v| v.as_u64())
            .unwrap_or(8) as usize;
        let row_elems = ple.get("row_elems").and_then(|v| v.as_u64()).unwrap_or(128) as usize;
        let parse_i64_vec = |key: &str| -> Vec<i64> {
            ple.get(key)
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|x| x.as_i64()).collect())
                .unwrap_or_default()
        };
        let multipliers = parse_i64_vec("layer_multipliers");
        let offsets = parse_i64_vec("head_offsets");
        let vocab_sizes = parse_i64_vec("head_vocab_sizes");
        if multipliers.len() < 2 || offsets.is_empty() || offsets.len() != vocab_sizes.len() {
            return None;
        }
        Some(Self {
            heads_per_ngram,
            row_elems,
            multipliers,
            offsets,
            vocab_sizes,
        })
    }

    fn row_ids(&self, history: &[u32]) -> Vec<u64> {
        let cur = i64::from(*history.last().unwrap_or(&0));
        let prev1 = if history.len() >= 2 {
            i64::from(history[history.len() - 2])
        } else {
            i64::from(BOS_TOKEN_ID)
        };
        let prev2 = if history.len() >= 3 {
            i64::from(history[history.len() - 3])
        } else {
            i64::from(BOS_TOKEN_ID)
        };
        let two = cur.wrapping_mul(self.multipliers[0]) ^ prev1.wrapping_mul(self.multipliers[1]);
        let m2 = self.multipliers.get(2).copied().unwrap_or(0);
        let three = two ^ prev2.wrapping_mul(m2);
        let mut out = Vec::with_capacity(self.offsets.len());
        for (h, (&off, &vsz)) in self.offsets.iter().zip(self.vocab_sizes.iter()).enumerate() {
            let raw = if h < self.heads_per_ngram { two } else { three } as u64;
            let idx = (off as u64).wrapping_add(raw % (vsz.max(1) as u64));
            out.push(idx);
        }
        out
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut e = 1u32;
        let mut m = mant;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e += 1;
        }
        let f_exp = 127 - 15 - (e - 1);
        return f32::from_bits(sign | (f_exp << 23) | ((m & 0x03ff) << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn f32_to_bf16_le(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let bf16 = (bits.wrapping_add(0x7fff + lsb) >> 16) as u16;
    bf16.to_le_bytes()
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct StepSlots {
    res_in: Option<(u64, usize)>,
    ple_embd: Option<(u64, usize)>,
    state_active: Option<(u64, usize)>,
    positions: Option<(u64, usize)>,
    kv_length: Option<(u64, usize)>,
    query_count: Option<(u64, usize)>,
    valid_tokens: Option<(u64, usize)>,
    q_cos: Option<(u64, usize)>,
    q_sin: Option<(u64, usize)>,
    gdn_state: Option<(u64, usize)>,
    gdn_state_fold: Option<(u64, usize)>,
    gdn_state_idx: Option<usize>,
    gdn_state_fold_idx: Option<usize>,
    gdn_accept: Option<(u64, usize)>,
    gdn_conv: Option<(u64, usize)>,
    ple_state: Option<(u64, usize)>,
    gdn_state_sel: Option<(u64, usize)>,
    gdn_conv_sel: Option<(u64, usize)>,
    qsa_raw_tail: Option<(u64, usize)>,
    qsa_tail_rows_out: Option<(u64, usize)>,
    cos_block_base: Option<(u64, usize)>,
    index_cos: Option<(u64, usize)>,
    index_sin: Option<(u64, usize)>,
    ple_tmp: Option<(u64, usize)>,
    feat_out: Option<(u64, usize)>,
    feat_rows_out: Option<(u64, usize)>,
    ple_state_rows_out: Option<(u64, usize)>,
    gdn_conv_rows: [Option<(u64, usize)>; 8],
    gdn_rec_in: Option<(u64, usize)>,
    gdn_rec_out: Option<(u64, usize)>,
    gdn_rec_in_idx: Option<usize>,
    gdn_rec_out_idx: Option<usize>,
    cache_location: Option<(u64, usize)>,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn f32_row_to_bf16_bytes(src: &[u8]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (i, chunk) in src.as_chunks::<4>().0.iter().take(32).enumerate() {
        let bits = u32::from_le_bytes(*chunk);
        let lsb = (bits >> 16) & 1;
        let bf16 = (bits.wrapping_add(0x7fff + lsb) >> 16) as u16;
        let bytes = bf16.to_le_bytes();
        out[2 * i] = bytes[0];
        out[2 * i + 1] = bytes[1];
    }
    out
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct Engine {
    ctx: tessera_gpukit::ax8860::Context,
    dflash: bool,
    state_active_zero: bool,
    diag: bool,
    dflash_trace: bool,
    rope: Vec<u8>,
    ple: Option<PleConfig>,
    gguf_file: Option<std::fs::File>,
    slots: StepSlots,
    loop_model: tessera_gpukit::ax8860::Kernel,
    loop_in: Vec<u64>,
    loop_out: Vec<u64>,
    head_model: tessera_gpukit::ax8860::Kernel,
    head_in: Vec<u64>,
    head_out: Vec<u64>,
    dfl_model: Option<tessera_gpukit::ax8860::Kernel>,
    dfl_in: Vec<u64>,
    dfl_out: Vec<u64>,
    inj_model: Option<tessera_gpukit::ax8860::Kernel>,
    inj_in: Vec<u64>,
    inj_out: Vec<u64>,
    ver_probe: Vec<(String, u64, usize)>,
    _pool: CmmPool<'static>,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
impl Engine {
    fn reset_state(&self) -> Result<(), Box<dyn std::error::Error>> {
        use tessera_gpukit::device::Device;
        for (ptr, sz) in [
            self.slots.gdn_state,
            self.slots.gdn_state_fold,
            self.slots.gdn_accept,
            self.slots.gdn_conv,
            self.slots.ple_state,
            self.slots.gdn_state_sel,
            self.slots.gdn_conv_sel,
            self.slots.qsa_raw_tail,
            self.slots.qsa_tail_rows_out,
            self.slots.ple_tmp,
            self.slots.feat_out,
            self.slots.feat_rows_out,
            self.slots.ple_state_rows_out,
            self.slots.gdn_rec_in,
            self.slots.gdn_rec_out,
        ]
        .into_iter()
        .flatten()
        {
            self.ctx.zero(ptr, sz)?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        for slot in self.slots.gdn_conv_rows.into_iter().flatten() {
            self.ctx.zero(slot.0, slot.1)?;
            self.ctx.flush_cache(slot.0, slot.1)?;
        }
        if self.dfl_in.len() >= 9 {
            for &idx in &[7usize, 8usize] {
                let sz = 5 * 2 * 2048 * 128 * 2;
                let _ = self.ctx.zero(self.dfl_in[idx], sz);
                self.ctx.flush_cache(self.dfl_in[idx], sz)?;
            }
        }
        Ok(())
    }

    fn commit_verify_state(
        &mut self,
        base_pos: i32,
        accepted: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use tessera_gpukit::device::Device;
        let n_acc = accepted.clamp(1, 8);
        let k = n_acc - 1;
        if let (Some((src, ssz)), Some((dst, dsz))) =
            (self.slots.gdn_conv_rows[k], self.slots.gdn_conv)
        {
            let len = ssz.min(dsz);
            self.ctx.invalidate_cache(src, len)?;
            if let (Some(sm), Some(dm)) = (self.ctx.mapped(src, len), self.ctx.mapped(dst, len)) {
                unsafe { std::ptr::copy_nonoverlapping(sm.as_ptr(), dm.as_ptr(), len) };
                self.ctx.flush_cache(dst, len)?;
            }
        }
        if let (Some((src, ssz)), Some((dst, dsz))) =
            (self.slots.ple_state_rows_out, self.slots.ple_state)
        {
            let stride = dsz;
            let off = k * stride;
            if off + stride <= ssz {
                self.ctx.invalidate_cache(src + off as u64, stride)?;
                if let (Some(sm), Some(dm)) =
                    (self.ctx.mapped(src, ssz), self.ctx.mapped(dst, stride))
                {
                    unsafe {
                        std::ptr::copy_nonoverlapping(sm.as_ptr().add(off), dm.as_ptr(), stride)
                    };
                    self.ctx.flush_cache(dst, stride)?;
                }
            }
        }
        if let (Some((src, ssz)), Some((dst, dsz))) =
            (self.slots.qsa_tail_rows_out, self.slots.qsa_raw_tail)
        {
            let slice_bytes = 4 * 128 * 2;
            if ssz >= 8 * 10 * slice_bytes && dsz >= 10 * 4096 * slice_bytes {
                self.ctx.invalidate_cache(src, 8 * 10 * slice_bytes)?;
                if let (Some(sm), Some(dm)) = (
                    self.ctx.mapped(src, 8 * 10 * slice_bytes),
                    self.ctx.mapped(dst, dsz),
                ) {
                    let s =
                        unsafe { std::slice::from_raw_parts(sm.as_ptr(), 8 * 10 * slice_bytes) };
                    let d = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), dsz) };
                    for r in 0..n_acc {
                        let blk = ((base_pos + r as i32).max(0) / 256) as usize % 4096;
                        for layer in 0..10usize {
                            let s_off = (r * 10 + layer) * slice_bytes;
                            let d_off = (layer * 4096 + blk) * slice_bytes;
                            d[d_off..d_off + slice_bytes]
                                .copy_from_slice(&s[s_off..s_off + slice_bytes]);
                            self.ctx.flush_cache(dst + d_off as u64, slice_bytes)?;
                        }
                    }
                }
            }
        }
        // O(1) zero-copy pointer swap of gdn_state <-> gdn_state_fold (avoids 62.9 MB memcpy/round)
        if let (Some(si), Some(fi)) = (self.slots.gdn_state_idx, self.slots.gdn_state_fold_idx) {
            self.loop_in.swap(si, fi);
            std::mem::swap(&mut self.slots.gdn_state, &mut self.slots.gdn_state_fold);
        }
        if let (Some((src, ssz)), Some((dst, dsz))) =
            (self.slots.gdn_rec_out, self.slots.gdn_rec_in)
        {
            let len = ssz.min(dsz);
            self.ctx.invalidate_cache(src, len)?;
            if let (Some(sm), Some(dm)) = (self.ctx.mapped(src, len), self.ctx.mapped(dst, len)) {
                unsafe { std::ptr::copy_nonoverlapping(sm.as_ptr(), dm.as_ptr(), len) };
                self.ctx.flush_cache(dst, len)?;
            }
        }
        Ok(())
    }

    fn write_token_embds(&self, toks: &[u32]) -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::FileExt;
        use tessera_gpukit::device::Device;

        let Some(ref file) = self.gguf_file else {
            return Ok(());
        };
        let Some((ptr, sz)) = self.slots.res_in else {
            return Ok(());
        };
        let row_bytes = 4 * 2048 * 4;
        let max_rows = (sz / row_bytes).max(1);
        let n_rows = toks.len().min(max_rows);
        let write_len = (n_rows * row_bytes).min(sz);
        let mapped = self.ctx.mapped(ptr, write_len).ok_or("res_in unmapped")?;
        let dst = unsafe { std::slice::from_raw_parts_mut(mapped.as_ptr(), write_len) };
        let mut bf16_row = [0u8; TOKEN_EMBD_ROW_BYTES as usize];
        for (r, &tok_id) in toks.iter().take(n_rows).enumerate() {
            let clamped = u64::from(tok_id).min(TOKEN_EMBD_VOCAB - 1);
            file.read_exact_at(
                &mut bf16_row,
                TOKEN_EMBD_OFFSET + clamped * TOKEN_EMBD_ROW_BYTES,
            )?;
            let row_base = r * row_bytes;
            for (i, pair) in bf16_row.as_chunks::<2>().0.iter().enumerate() {
                let f_bits = (u16::from_le_bytes(*pair) as u32) << 16;
                let fb = f_bits.to_le_bytes();
                for branch in 0..4usize {
                    let off = row_base + (branch * 2048 + i) * 4;
                    if off + 4 <= write_len {
                        dst[off..off + 4].copy_from_slice(&fb);
                    }
                }
            }
        }
        self.ctx.flush_cache(ptr, write_len)?;
        Ok(())
    }

    fn write_ple_embds(&self, history: &[u32], q: usize) -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::FileExt;
        use tessera_gpukit::device::Device;

        let (Some(ple), Some(file), Some((ptr, sz))) =
            (&self.ple, &self.gguf_file, self.slots.ple_embd)
        else {
            return Ok(());
        };
        let row_out_bytes = ple.offsets.len() * ple.row_elems * 2;
        let write_len = (q * row_out_bytes).min(sz);
        let mapped = self.ctx.mapped(ptr, write_len).ok_or("ple_embd unmapped")?;
        let dst = unsafe { std::slice::from_raw_parts_mut(mapped.as_ptr(), write_len) };
        let mut row_buf = [0u8; PLE_ROW_BYTES as usize];
        let mut cursor = 0usize;
        let base_len = history.len().saturating_sub(q);
        for slot in 0..q {
            let end = (base_len + slot + 1).min(history.len());
            let row_ids = ple.row_ids(&history[..end]);
            for rid in row_ids {
                file.read_exact_at(&mut row_buf, PLE_OFFSET + rid * PLE_ROW_BYTES)?;
                for block in 0..4usize {
                    let base = block * 34;
                    let scale = f16_to_f32(u16::from_le_bytes([row_buf[base], row_buf[base + 1]]));
                    for &qb in &row_buf[base + 2..base + 34] {
                        if cursor + 2 <= write_len {
                            let v = (qb as i8) as f32 * scale;
                            dst[cursor..cursor + 2].copy_from_slice(&f32_to_bf16_le(v));
                            cursor += 2;
                        }
                    }
                }
            }
        }
        self.ctx.flush_cache(ptr, write_len)?;
        Ok(())
    }

    fn write_step_state(
        &self,
        pos: i32,
        kv_len: i32,
        toks: &[u32],
        history: &[u32],
        prev_accepted: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use tessera_gpukit::device::Device;
        self.write_token_embds(toks)?;
        let q: i32 = if self.dflash {
            toks.len().clamp(1, 8) as i32
        } else {
            1
        };
        self.write_ple_embds(history, q as usize)?;
        if pos < 0 || kv_len < 1 {
            return Err(format!("invalid state: pos={pos} kv_len={kv_len} q={q}").into());
        }
        if let Some((ptr, sz)) = self.slots.state_active {
            let active = if pos > 0 && !self.state_active_zero {
                1.0f32
            } else {
                0.0f32
            };
            let bytes = active.to_le_bytes();
            let take = bytes.len().min(sz);
            self.ctx.upload(ptr, &bytes[..take])?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.kv_length {
            let eff_kv = (pos + q).max(kv_len);
            self.ctx.upload(ptr, &eff_kv.to_le_bytes())?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.query_count {
            self.ctx.upload(ptr, &q.to_le_bytes())?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.valid_tokens {
            self.ctx.upload(ptr, &q.to_le_bytes())?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.gdn_accept {
            let mut bytes = [0u8; 32];
            for k in 0..prev_accepted.min(8) {
                bytes[k * 4..k * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
            }
            let take = bytes.len().min(sz);
            self.ctx.upload(ptr, &bytes[..take])?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.positions {
            let mut bytes = Vec::with_capacity((q as usize) * 4);
            for off in 0..q {
                bytes.extend_from_slice(&(pos + off).to_le_bytes());
            }
            let take = bytes.len().min(sz);
            self.ctx.upload(ptr, &bytes[..take])?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.cache_location {
            let mut bytes = Vec::with_capacity((q as usize) * 4);
            for off in 0..q {
                bytes.extend_from_slice(&(pos + off).to_le_bytes());
            }
            let take = bytes.len().min(sz);
            self.ctx.upload(ptr, &bytes[..take])?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.cos_block_base {
            let blk = pos.max(0) / 4;
            let bytes = blk.to_le_bytes();
            self.ctx.upload(ptr, &bytes)?;
            self.ctx.flush_cache(ptr, sz.min(64))?;
        }
        if self.rope.len() >= 2 * ROPE_HALF_BYTES {
            let blk = (pos.max(0) / 4) as usize;
            let idx_len = 4 * 64;
            for (slot, is_sin) in [(self.slots.index_cos, false), (self.slots.index_sin, true)] {
                if let Some((ptr, sz)) = slot {
                    let take = idx_len.min(sz);
                    if let Some(m) = self.ctx.mapped(ptr, take) {
                        let dst = unsafe { std::slice::from_raw_parts_mut(m.as_ptr(), take) };
                        for off in 0..4usize {
                            let base = off * 64;
                            if base + 64 <= take {
                                let row = ((blk + off) * 4) % ROPE_POSITIONS;
                                let r_off = if is_sin { ROPE_HALF_BYTES } else { 0 }
                                    + row * ROPE_ROW_F32_BYTES;
                                dst[base..base + 64].copy_from_slice(&f32_row_to_bf16_bytes(
                                    &self.rope[r_off..r_off + ROPE_ROW_F32_BYTES],
                                ));
                            }
                        }
                        self.ctx.flush_cache(ptr, take)?;
                    }
                }
            }
            let write_len = (q as usize) * 64;
            if let Some((ptr, sz)) = self.slots.q_cos {
                let take = write_len.min(sz);
                if let Some(m) = self.ctx.mapped(ptr, take) {
                    let dst = unsafe { std::slice::from_raw_parts_mut(m.as_ptr(), take) };
                    for off in 0..q {
                        let base = (off as usize) * 64;
                        if base + 64 <= take {
                            let row = ((pos + off).max(0) as usize) % ROPE_POSITIONS;
                            let c_off = row * ROPE_ROW_F32_BYTES;
                            dst[base..base + 64].copy_from_slice(&f32_row_to_bf16_bytes(
                                &self.rope[c_off..c_off + ROPE_ROW_F32_BYTES],
                            ));
                        }
                    }
                    self.ctx.flush_cache(ptr, take)?;
                }
            }
            if let Some((ptr, sz)) = self.slots.q_sin {
                let take = write_len.min(sz);
                if let Some(m) = self.ctx.mapped(ptr, take) {
                    let dst = unsafe { std::slice::from_raw_parts_mut(m.as_ptr(), take) };
                    for off in 0..q {
                        let base = (off as usize) * 64;
                        if base + 64 <= take {
                            let row = ((pos + off).max(0) as usize) % ROPE_POSITIONS;
                            let s_off = ROPE_HALF_BYTES + row * ROPE_ROW_F32_BYTES;
                            dst[base..base + 64].copy_from_slice(&f32_row_to_bf16_bytes(
                                &self.rope[s_off..s_off + ROPE_ROW_F32_BYTES],
                            ));
                        }
                    }
                    self.ctx.flush_cache(ptr, take)?;
                }
            }
        }
        Ok(())
    }

    fn read_draft_score0(&self) -> f32 {
        use tessera_gpukit::device::Device;
        let Some(&ptr) = self.dfl_out.get(5) else {
            return 0.0;
        };
        let _ = self.ctx.invalidate_cache(ptr, 4);
        if let Some(m) = self.ctx.mapped(ptr, 4) {
            let s = unsafe { std::slice::from_raw_parts(m.as_ptr(), 4) };
            return f32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        }
        0.0
    }

    fn read_draft_tokens(&self, mask_id: u32) -> [u32; 7] {
        use tessera_gpukit::device::Device;
        let mut out = [mask_id; 7];
        let Some(&id_ptr) = self.dfl_out.get(4) else {
            return out;
        };
        let sz = 7 * 16 * 4;
        let _ = self.ctx.invalidate_cache(id_ptr, sz);
        let Some(id_m) = self.ctx.mapped(id_ptr, sz) else {
            return out;
        };
        let ids_raw = unsafe { std::slice::from_raw_parts(id_m.as_ptr(), sz) };
        let ids = ids_raw.as_chunks::<4>().0;
        let scores_opt = self.dfl_out.get(5).and_then(|&sp| {
            let _ = self.ctx.invalidate_cache(sp, sz);
            self.ctx
                .mapped(sp, sz)
                .map(|m| unsafe { std::slice::from_raw_parts(m.as_ptr(), sz) })
        });
        for k in 0..7usize {
            let mut best_id = None;
            let mut best_s = f32::NEG_INFINITY;
            if let Some(s_raw) = scores_opt {
                let scores = s_raw.as_chunks::<4>().0;
                for j in 0..16usize {
                    let raw = i32::from_le_bytes(ids[k * 16 + j]);
                    let s = f32::from_le_bytes(scores[k * 16 + j]);
                    if (0..248_320).contains(&raw) && s.is_finite() && s > best_s {
                        best_s = s;
                        best_id = Some(raw as u32);
                    }
                }
            } else {
                let raw = i32::from_le_bytes(ids[k * 16]);
                if (0..248_320).contains(&raw) {
                    best_id = Some(raw as u32);
                }
            }
            if let Some(id) = best_id {
                out[k] = id;
            }
        }
        out
    }

    fn run_dflash_draft(
        &self,
        inj_pos: i32,
        inj_len: usize,
        anchor_tok: u32,
        mask_id: u32,
    ) -> Result<[u32; 7], Box<dyn std::error::Error>> {
        use tessera_gpukit::device::Device;
        let Some(ref dfl) = self.dfl_model else {
            return Ok([mask_id; 7]);
        };
        if self.dfl_in.len() >= 9 {
            // [00] feats: transpose feat_rows_out [5, 8, 2048] bf16 -> [8, 10240] bf16
            if let Some((fp, fsz)) = self.slots.feat_rows_out {
                let _ = self.ctx.invalidate_cache(fp, fsz);
                let dst_ptr = self.dfl_in[0];
                let dst_sz = 8 * 10240 * 2;
                if fsz >= dst_sz
                    && let (Some(sm), Some(dm)) = (
                        self.ctx.mapped(fp, dst_sz),
                        self.ctx.mapped(dst_ptr, dst_sz),
                    )
                {
                    let src = unsafe { std::slice::from_raw_parts(sm.as_ptr(), dst_sz) };
                    let dst = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), dst_sz) };
                    let row_bytes = 2048 * 2;
                    let valid_r = inj_len.clamp(1, 8);
                    for l in 0..5usize {
                        for r in 0..8usize {
                            let d_off = (r * 5 + l) * row_bytes;
                            if r < valid_r {
                                let s_off = (l * 8 + r) * row_bytes;
                                dst[d_off..d_off + row_bytes]
                                    .copy_from_slice(&src[s_off..s_off + row_bytes]);
                            } else {
                                dst[d_off..d_off + row_bytes].fill(0);
                            }
                        }
                    }
                    let _ = self.ctx.flush_cache(dst_ptr, dst_sz);
                }
            }
            // [01] emb: BF16 embeddings for [newly_accepted_anchor, MASK x 7]
            if let Some(ref file) = self.gguf_file {
                use std::os::unix::fs::FileExt;
                let dst_ptr = self.dfl_in[1];
                let dst_sz = 8 * 2048 * 2;
                if let Some(dm) = self.ctx.mapped(dst_ptr, dst_sz) {
                    let dst = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), dst_sz) };
                    let mut draft_emb = [mask_id; 8];
                    draft_emb[0] = anchor_tok;
                    for (r, &tid) in draft_emb.iter().enumerate() {
                        let clamped = u64::from(tid).min(TOKEN_EMBD_VOCAB - 1);
                        let off = r * (TOKEN_EMBD_ROW_BYTES as usize);
                        let _ = file.read_exact_at(
                            &mut dst[off..off + TOKEN_EMBD_ROW_BYTES as usize],
                            TOKEN_EMBD_OFFSET + clamped * TOKEN_EMBD_ROW_BYTES,
                        );
                    }
                    let _ = self.ctx.flush_cache(dst_ptr, dst_sz);
                }
            }
            // [02] bias: [8, 2064] f32
            {
                let dst_ptr = self.dfl_in[2];
                let dst_sz = 8 * 2064 * 4;
                if let Some(dm) = self.ctx.mapped(dst_ptr, dst_sz) {
                    let dst = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), dst_sz) };
                    let neg = (-1.0e4f32).to_le_bytes();
                    let zero = 0.0f32.to_le_bytes();
                    let win_valid = (inj_pos.max(0) as usize).min(2048);
                    let inj_valid = inj_len.clamp(1, 8);
                    for r in 0..8usize {
                        for c in 0..2064usize {
                            let valid = c < win_valid
                                || (2048..2048 + inj_valid).contains(&c)
                                || (c >= 2056 && (c - 2056) <= r);
                            let off = (r * 2064 + c) * 4;
                            dst[off..off + 4].copy_from_slice(if valid { &zero } else { &neg });
                        }
                    }
                    let _ = self.ctx.flush_cache(dst_ptr, dst_sz);
                }
            }
            // [03..06] DFlash2 head_dim=128 RoPE (64 distinct freqs, theta=1e7)
            let pos_after = inj_pos + inj_len.clamp(1, 8) as i32;
            for (slot, (base_pos, is_sin)) in [
                (3usize, (inj_pos, false)),
                (4usize, (inj_pos, true)),
                (5usize, (pos_after, false)),
                (6usize, (pos_after, true)),
            ] {
                let dst_ptr = self.dfl_in[slot];
                let dst_sz = 8 * 64 * 4;
                if let Some(dm) = self.ctx.mapped(dst_ptr, dst_sz) {
                    let dst = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), dst_sz) };
                    for r in 0..8usize {
                        let p = (base_pos + r as i32).max(0) as f64;
                        let d_off = r * 64 * 4;
                        for i in 0..64usize {
                            let inv = 10_000_000.0f64.powf(-((2 * i) as f64) / 128.0);
                            let angle = p * inv;
                            let val = (if is_sin { angle.sin() } else { angle.cos() }) as f32;
                            dst[d_off + i * 4..d_off + i * 4 + 4]
                                .copy_from_slice(&val.to_le_bytes());
                        }
                    }
                    self.ctx.flush_cache(dst_ptr, dst_sz)?;
                }
            }
        }
        self.ctx.run_sync(dfl, &self.dfl_in, &self.dfl_out)?;
        // Copy only accepted rows (0..inj_len) with per-row % 2048 wrap into k_cache/v_cache
        if self.dfl_in.len() >= 9 && self.dfl_out.len() >= 2 {
            let n_rows = inj_len.clamp(1, 8);
            let row_bytes = 128 * 2;
            for (out_i, in_i) in [(0usize, 7usize), (1usize, 8usize)] {
                let s_ptr = self.dfl_out[out_i];
                let d_ptr = self.dfl_in[in_i];
                let s_sz = 5 * 2 * 8 * row_bytes;
                let d_sz = 5 * 2 * 2048 * row_bytes;
                self.ctx.invalidate_cache(s_ptr, s_sz)?;
                if let (Some(sm), Some(dm)) =
                    (self.ctx.mapped(s_ptr, s_sz), self.ctx.mapped(d_ptr, d_sz))
                {
                    let src = unsafe { std::slice::from_raw_parts(sm.as_ptr(), s_sz) };
                    let dst = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), d_sz) };
                    for r in 0..n_rows {
                        let win_pos = ((inj_pos + r as i32).max(0) as usize) % 2048;
                        for h in 0..10usize {
                            let s_off = (h * 8 + r) * row_bytes;
                            let d_off = (h * 2048 + win_pos) * row_bytes;
                            dst[d_off..d_off + row_bytes]
                                .copy_from_slice(&src[s_off..s_off + row_bytes]);
                            self.ctx.flush_cache(d_ptr + d_off as u64, row_bytes)?;
                        }
                    }
                }
            }
        }
        if self.diag && inj_pos <= 6 {
            for (i, (&ptr, sp)) in self.dfl_out.iter().zip(dfl.outputs()).enumerate() {
                let take = (sp.bytes as usize).clamp(4, 64);
                let _ = self.ctx.invalidate_cache(ptr, take);
                if let Some(m) = self.ctx.mapped(ptr, take) {
                    let s = unsafe { std::slice::from_raw_parts(m.as_ptr(), take) };
                    let vals: Vec<i32> = s
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .take(8)
                        .map(|c| i32::from_le_bytes(*c))
                        .collect();
                    eprintln!("  [dfl_out {i:02}] i32={vals:?}");
                }
            }
        }
        Ok(self.read_draft_tokens(mask_id))
    }

    fn prefill_batch(
        &self,
        pos: i32,
        kv_len: i32,
        toks: &[u32],
        history: &[u32],
        prev_accepted: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.write_step_state(pos, kv_len, toks, history, prev_accepted)?;
        self.ctx
            .run_sync(&self.loop_model, &self.loop_in, &self.loop_out)?;
        Ok(())
    }

    fn step_batch(
        &self,
        pos: i32,
        kv_len: i32,
        toks: &[u32],
        history: &[u32],
        prev_accepted: usize,
    ) -> Result<(f64, Vec<i32>), Box<dyn std::error::Error>> {
        use std::time::Instant;
        use tessera_gpukit::device::Device;

        let tok_id = *toks.first().unwrap_or(&0);
        self.write_step_state(pos, kv_len, toks, history, prev_accepted)?;
        let t0 = Instant::now();
        self.ctx
            .run_sync(&self.loop_model, &self.loop_in, &self.loop_out)?;
        if let Some(ref inj) = self.inj_model {
            if let (Some((fp, fsz)), Some(&inj0)) = (self.slots.feat_out, self.inj_in.first()) {
                let inj0_sz = inj.inputs()[0].bytes.max(64) as usize;
                let copy_len = fsz.min(inj0_sz);
                if let (Some(src_m), Some(dst_m)) = (
                    self.ctx.mapped(fp, copy_len),
                    self.ctx.mapped(inj0, copy_len),
                ) {
                    let _ = self.ctx.invalidate_cache(fp, copy_len);
                    unsafe {
                        std::ptr::copy_nonoverlapping(src_m.as_ptr(), dst_m.as_ptr(), copy_len);
                    }
                    let _ = self.ctx.flush_cache(inj0, copy_len);
                }
            }
            self.ctx.run_sync(inj, &self.inj_in, &self.inj_out)?;
        }
        self.ctx
            .run_sync(&self.head_model, &self.head_in, &self.head_out)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

        if self.diag && pos == 0 && self.dflash {
            for (name, ptr, sz) in &self.ver_probe {
                let _ = self.ctx.invalidate_cache(*ptr, *sz);
                if let Some(m) = self.ctx.mapped(*ptr, *sz) {
                    let s = unsafe { std::slice::from_raw_parts(m.as_ptr(), *sz) };
                    let nz_bytes = s.iter().filter(|&&b| b != 0).count();
                    if nz_bytes > 0 {
                        eprintln!("  [probe pos=0] {name} bytes={sz} nz_bytes={nz_bytes}");
                    }
                }
            }
        }
        if self.diag && pos <= 6 {
            let mut in_stat = (0.0f32, 0.0f32, 0usize, 0usize);
            if let Some((in0, sz)) = self.slots.res_in {
                let mut raw = vec![0u8; sz];
                self.ctx.download(in0, &mut raw)?;
                in_stat = f32_stats(&raw);
            }
            let mut res_stat = (0.0f32, 0.0f32, 0usize, 0usize);
            if let Some(&loop_out0) = self.loop_out.first() {
                let sz = self.loop_model.outputs()[0].bytes.max(64) as usize;
                self.ctx.invalidate_cache(loop_out0, sz)?;
                let mut raw = vec![0u8; sz];
                self.ctx.download(loop_out0, &mut raw)?;
                res_stat = f32_stats(&raw);
            }
            let mut gdn_stat = (0.0f32, 0.0f32, 0usize, 0usize);
            if let Some((gp, gsz)) = self.slots.gdn_state {
                let take = gsz.min(1024 * 1024);
                let _ = self.ctx.invalidate_cache(gp, take);
                let mut raw = vec![0u8; take];
                if self.ctx.download(gp, &mut raw).is_ok() {
                    gdn_stat = f32_stats(&raw);
                }
            }
            let mut fold_nz = 0usize;
            if let Some((fp, fsz)) = self.slots.gdn_state_fold {
                let take = fsz.min(1024 * 1024);
                let _ = self.ctx.invalidate_cache(fp, take);
                let mut raw = vec![0u8; take];
                if self.ctx.download(fp, &mut raw).is_ok() {
                    fold_nz = f32_stats(&raw).3;
                }
            }
            let mut conv_nz = 0usize;
            if let Some((cp, csz)) = self.slots.gdn_conv {
                let take = csz.min(256 * 1024);
                let _ = self.ctx.invalidate_cache(cp, take);
                let mut raw = vec![0u8; take];
                if self.ctx.download(cp, &mut raw).is_ok() {
                    conv_nz = f32_stats(&raw).3;
                }
            }
            let active = if pos > 0 && !self.state_active_zero {
                1.0f32
            } else {
                0.0f32
            };
            eprintln!(
                "  [diag] pos={pos} kv_len={kv_len} tok={tok_id} active={active} res_in=({:.3},{:.3},nan={},nz={}) res_out=({:.3},{:.3},nan={},nz={}) gdn=({:.3},{:.3},nan={},nz={}) fold_nz={fold_nz} conv_nz={conv_nz}",
                in_stat.0,
                in_stat.1,
                in_stat.2,
                in_stat.3,
                res_stat.0,
                res_stat.1,
                res_stat.2,
                res_stat.3,
                gdn_stat.0,
                gdn_stat.1,
                gdn_stat.2,
                gdn_stat.3
            );
        }

        let mut argmaxes = Vec::new();
        if let Some(&out0) = self.head_out.first() {
            let sz = self.head_model.outputs()[0].bytes.max(64) as usize;
            let row_bytes = 248_320 * 4;
            if self.dflash && sz < row_bytes {
                self.ctx.invalidate_cache(out0, sz)?;
                let mapped = self.ctx.mapped(out0, sz).ok_or("head_out unmapped")?;
                let raw = unsafe { std::slice::from_raw_parts(mapped.as_ptr(), sz) };
                for c in raw.as_chunks::<4>().0.iter().take(8) {
                    argmaxes.push(i32::from_le_bytes(*c));
                }
            } else if sz >= row_bytes {
                let n_rows = if self.dflash {
                    (sz / row_bytes).clamp(1, 8)
                } else {
                    1
                };
                let read_sz = n_rows * row_bytes;
                self.ctx.invalidate_cache(out0, read_sz)?;
                let mapped = self.ctx.mapped(out0, read_sz).ok_or("head_out unmapped")?;
                let raw = unsafe { std::slice::from_raw_parts(mapped.as_ptr(), read_sz) };
                for r in 0..n_rows {
                    let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                    let mut best_v = f32::NEG_INFINITY;
                    let mut best_i = 0i32;
                    for (idx, c) in row.as_chunks::<4>().0.iter().enumerate() {
                        let v = f32::from_le_bytes(*c);
                        if v.is_finite() && v > best_v {
                            best_v = v;
                            best_i = idx as i32;
                        }
                    }
                    argmaxes.push(best_i);
                    if self.diag && r == 0 && pos <= 6 {
                        let st = f32_stats(row);
                        eprintln!(
                            "  [diag] pos={pos} q={} logits=(min={:.4},max={:.4},nan={},nz={}) argmax={best_i} best={best_v:.5}",
                            toks.len(),
                            st.0,
                            st.1,
                            st.2,
                            st.3
                        );
                    }
                }
            }
        }
        if argmaxes.is_empty() {
            argmaxes.push(0);
        }
        Ok((elapsed_ms, argmaxes))
    }

    fn step(
        &self,
        pos: i32,
        kv_len: i32,
        tok_id: u32,
        history: &[u32],
    ) -> Result<(f64, i32), Box<dyn std::error::Error>> {
        let prev = if pos > 0 { 1 } else { 0 };
        let (ms, v) = self.step_batch(pos, kv_len, &[tok_id], history, prev)?;
        Ok((ms, v[0]))
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn f32_stats(raw: &[u8]) -> (f32, f32, usize, usize) {
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    let mut nan = 0usize;
    let mut nz = 0usize;
    for c in raw.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*c);
        if v.is_nan() {
            nan += 1;
        } else {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
            if v != 0.0 {
                nz += 1;
            }
        }
    }
    (mn, mx, nan, nz)
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn load_bank_map(
    json_path: &std::path::Path,
) -> Result<std::collections::HashMap<String, BankEntry>, Box<dyn std::error::Error>> {
    use std::collections::HashMap;
    let val: serde_json::Value = serde_json::from_slice(&std::fs::read(json_path)?)?;
    let default_file = val
        .get("file")
        .and_then(|v| v.as_str())
        .unwrap_or("qwen4exp-banks.bin")
        .to_string();
    let banks = val
        .get("banks")
        .and_then(|v| v.as_object())
        .ok_or("missing banks object in qwen4exp-banks.json")?;
    let mut map = HashMap::with_capacity(banks.len());
    for (name, entry) in banks {
        let file = entry
            .get("file")
            .and_then(|v| v.as_str())
            .unwrap_or(&default_file)
            .to_string();
        let offset = entry
            .get("off")
            .or_else(|| entry.get("offset"))
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("missing off for bank {name}"))?;
        let bytes = entry
            .get("bytes")
            .or_else(|| entry.get("nbytes"))
            .or_else(|| entry.get("size"))
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("missing bytes for bank {name}"))?;
        map.insert(
            name.clone(),
            BankEntry {
                file,
                offset,
                bytes,
            },
        );
    }
    Ok(map)
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn stream_bank(
    ctx: &tessera_gpukit::ax8860::Context,
    path: &std::path::Path,
    offset: u64,
    bytes: usize,
    dst_ptr: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use tessera_gpukit::device::Device;

    let mapped = ctx.mapped(dst_ptr, bytes).ok_or("mapped pointer missing")?;
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    let chunk_cap = 64usize * 1024 * 1024;
    let mut done = 0usize;
    while done < bytes {
        let step = (bytes - done).min(chunk_cap);
        let slice = unsafe { std::slice::from_raw_parts_mut(mapped.as_ptr().add(done), step) };
        file.read_exact(slice)?;
        done += step;
    }
    ctx.flush_cache(dst_ptr, bytes)?;
    Ok(())
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn manifest_names(manifest: &serde_json::Value, key: &str) -> Vec<String> {
    manifest["kernels"][key]["in"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v["name"].as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn read_http_request(
    stream: &mut std::net::TcpStream,
) -> Result<(String, String, Vec<u8>), Box<dyn std::error::Error>> {
    use std::io::Read;
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Err("connection closed before headers".into());
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > 64 * 1024 {
            return Err("request headers too large".into());
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.lines();
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut content_len = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }
    let body_start = header_end + 4;
    let mut body = buf[body_start..].to_vec();
    while body.len() < content_len {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_len);
    Ok((method, path, body))
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn write_http(
    stream: &mut std::net::TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    use std::io::Write;
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
const IM_START_ID: u32 = 248_045;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const IM_END_ID: u32 = 248_046;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const THINK_START_ID: u32 = 248_068;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
const THINK_END_ID: u32 = 248_069;

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn encode_chat_prompt(req: &serde_json::Value, vocab: &Vocab) -> Vec<u32> {
    if let Some(arr) = req.get("messages").and_then(|v| v.as_array())
        && !arr.is_empty()
    {
        let mut out = Vec::new();
        for msg in arr {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = msg.get("content").and_then(|v| v.as_str()).unwrap_or("");
            out.push(IM_START_ID);
            out.extend(vocab.encode(&format!("{role}\n{content}")));
            out.push(IM_END_ID);
            out.extend(vocab.encode("\n"));
        }
        out.push(IM_START_ID);
        out.extend(vocab.encode("assistant\n"));
        out.push(THINK_START_ID);
        out.extend(vocab.encode("\n\n"));
        out.push(THINK_END_ID);
        out.extend(vocab.encode("\n\n"));
        return out;
    }
    let raw = req.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
    vocab.encode(raw)
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::HashMap;
    use std::env;
    use std::fs;
    use std::io::Write;
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::time::Instant;
    use tessera_gpukit::ax8860::Context;
    use tessera_gpukit::device::Device;

    let mut host = "127.0.0.1".to_string();
    let mut port = 18190u16;
    let mut kdir = PathBuf::from("/mnt/models/release_35b_v2_1228/kdir");
    let mut gguf_arg = PathBuf::from("/mnt/models/deploy_1223/35b/1m/Qwen4-35B-A3B-NVFP4.gguf");
    let mut dflash = false;
    let mut state_active_zero = false;
    let mut diag = false;
    let mut dflash_trace = false;
    let mut dfl_axmodel =
        PathBuf::from("/mnt/models/release_35b_v2_1228/pack_fused/dfl_step_fused_mxfp8.axmodel");
    let mut dflash_pack =
        PathBuf::from("/mnt/models/release_35b_v2_1228/pack_fused/dflash_pack.json");
    let mut dfl_inject_axmodel =
        PathBuf::from("/mnt/models/deploy_1223/35b/1m/drafter_pack/dfl_inject256_mxfp8.axmodel");
    let mut ver_head_axmodel: Option<PathBuf> = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--host" => host = args.next().ok_or("missing value for --host")?,
            "--port" => port = args.next().ok_or("missing value for --port")?.parse()?,
            "--kdir" => kdir = PathBuf::from(args.next().ok_or("missing value for --kdir")?),
            "--gguf" => gguf_arg = PathBuf::from(args.next().ok_or("missing value for --gguf")?),
            "--dflash" => dflash = true,
            "--state-active-zero" => state_active_zero = true,
            "--diag" => diag = true,
            "--dflash-trace" => dflash_trace = true,
            "--dfl-axmodel" => {
                dfl_axmodel = PathBuf::from(args.next().ok_or("missing value for --dfl-axmodel")?)
            }
            "--dflash-pack" => {
                dflash_pack = PathBuf::from(args.next().ok_or("missing value for --dflash-pack")?)
            }
            "--dfl-inject-axmodel" => {
                dfl_inject_axmodel = PathBuf::from(
                    args.next()
                        .ok_or("missing value for --dfl-inject-axmodel")?,
                )
            }
            "--ver-head-axmodel" => {
                ver_head_axmodel = Some(PathBuf::from(
                    args.next().ok_or("missing value for --ver-head-axmodel")?,
                ))
            }
            other => return Err(format!("unexpected argument: {other}").into()),
        }
    }

    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(kdir.join("manifest.json"))?)?;
    let banks = load_bank_map(&kdir.join("qwen4exp-banks.json"))?;
    let rope_path = kdir.join("rope.bin");
    let rope = if rope_path.exists() {
        fs::read(&rope_path)?
    } else {
        Vec::new()
    };
    let gguf_path = gguf_arg.exists().then_some(gguf_arg);
    let vocab = if let Some(ref p) = gguf_path {
        Vocab::from_gguf(p)?
    } else {
        Vocab {
            tokens: Vec::new(),
            to_id: HashMap::new(),
            max_len: 1,
        }
    };
    let has_gguf = gguf_path.is_some();
    let vocab_size = vocab.tokens.len();
    let ple = PleConfig::from_json(&kdir.join("qwen4exp.json"));
    let has_ple = ple.is_some();

    let ctx_ref: &'static Context = Box::leak(Box::new(Context::new(0)?));
    let mut pool = CmmPool::new(ctx_ref);
    let mut shared: HashMap<String, u64> = HashMap::new();
    let mut slots = StepSlots {
        res_in: None,
        ple_embd: None,
        state_active: None,
        positions: None,
        kv_length: None,
        query_count: None,
        valid_tokens: None,
        q_cos: None,
        q_sin: None,
        gdn_state: None,
        gdn_state_fold: None,
        gdn_state_idx: None,
        gdn_state_fold_idx: None,
        gdn_accept: None,
        gdn_conv: None,
        ple_state: None,
        gdn_state_sel: None,
        gdn_conv_sel: None,
        qsa_raw_tail: None,
        qsa_tail_rows_out: None,
        cos_block_base: None,
        index_cos: None,
        index_sin: None,
        ple_tmp: None,
        feat_out: None,
        feat_rows_out: None,
        ple_state_rows_out: None,
        gdn_conv_rows: [None; 8],
        gdn_rec_in: None,
        gdn_rec_out: None,
        gdn_rec_in_idx: None,
        gdn_rec_out_idx: None,
        cache_location: None,
    };

    let t_load = Instant::now();
    let (loop_file, loop_key) = if dflash {
        ("verify8_loop40_1m.axmodel", "ver_loop40")
    } else {
        ("dec_loop40_1m.axmodel", "dec_loop40")
    };
    let loop_blob = fs::read(kdir.join(loop_file))?;
    let loop_model = ctx_ref.load_axmodel(&loop_blob)?;
    drop(loop_blob);
    let loop_names = manifest_names(&manifest, loop_key);
    let mut loop_in = Vec::with_capacity(loop_model.inputs().len());
    let mut ver_probe: Vec<(String, u64, usize)> = Vec::new();
    for (i, spec) in loop_model.inputs().iter().enumerate() {
        let bytes = spec.bytes.max(64) as usize;
        let name = loop_names.get(i).map(String::as_str).unwrap_or("");
        if let Some(b) = banks.get(name)
            && b.bytes as usize <= bytes
        {
            let ptr = pool.alloc_cached(bytes)?;
            stream_bank(
                ctx_ref,
                &kdir.join(&b.file),
                b.offset,
                b.bytes as usize,
                ptr,
            )?;
            shared.insert(name.to_string(), ptr);
            loop_in.push(ptr);
            continue;
        }
        let ptr = if bytes > 256 * 1024 * 1024 {
            let p = pool.alloc_uncached(bytes)?;
            let zero_len = if name == "qsa_index_cache" {
                bytes
            } else {
                bytes.min(256 * 1024 * 1024)
            };
            if let Some(m) = ctx_ref.mapped(p, zero_len) {
                unsafe { std::ptr::write_bytes(m.as_ptr(), 0, zero_len) };
                eprintln!(
                    "  [init] zeroed {name} {}/{bytes} bytes (uncached)",
                    zero_len
                );
            }
            p
        } else {
            let p = pool.alloc_cached(bytes)?;
            ctx_ref.zero(p, bytes)?;
            if name == "pages" {
                let n = (bytes / 4).min(4096);
                let mut pg = Vec::with_capacity(n * 4);
                for idx in 0..n {
                    pg.extend_from_slice(&(idx as i32).to_le_bytes());
                }
                ctx_ref.upload(p, &pg)?;
            }
            ctx_ref.flush_cache(p, bytes)?;
            if dflash {
                eprintln!(
                    "  [ver_in {i:02}] {name} bytes={bytes} shape={:?}",
                    spec.shape
                );
                if bytes <= 128 * 1024 * 1024 {
                    ver_probe.push((name.to_string(), p, bytes));
                }
            }
            match name {
                "res_in" => slots.res_in = Some((p, bytes)),
                "ple_embd" => slots.ple_embd = Some((p, bytes)),
                "state_active" => slots.state_active = Some((p, bytes)),
                "positions" => slots.positions = Some((p, bytes)),
                "kv_length" => slots.kv_length = Some((p, bytes)),
                "query_count" => slots.query_count = Some((p, bytes)),
                "valid_tokens" => slots.valid_tokens = Some((p, bytes)),
                "q_cos" => slots.q_cos = Some((p, bytes)),
                "q_sin" => slots.q_sin = Some((p, bytes)),
                "gdn_state" => {
                    slots.gdn_state = Some((p, bytes));
                    slots.gdn_state_idx = Some(i);
                }
                "gdn_state_fold" => {
                    slots.gdn_state_fold = Some((p, bytes));
                    slots.gdn_state_fold_idx = Some(i);
                }
                "gdn_accept" => slots.gdn_accept = Some((p, bytes)),
                "gdn_conv" => slots.gdn_conv = Some((p, bytes)),
                "ple_state" => slots.ple_state = Some((p, bytes)),
                "gdn_state_sel" => slots.gdn_state_sel = Some((p, bytes)),
                "gdn_conv_sel" => slots.gdn_conv_sel = Some((p, bytes)),
                "qsa_raw_tail" => {
                    eprintln!("  [init] qsa_raw_tail bytes={bytes} shape={:?}", spec.shape);
                    slots.qsa_raw_tail = Some((p, bytes));
                }
                "qsa_tail_rows_out" => {
                    eprintln!(
                        "  [init] qsa_tail_rows_out bytes={bytes} shape={:?}",
                        spec.shape
                    );
                    slots.qsa_tail_rows_out = Some((p, bytes));
                }
                "cos_block_base" => {
                    eprintln!(
                        "  [init] cos_block_base bytes={bytes} shape={:?}",
                        spec.shape
                    );
                    slots.cos_block_base = Some((p, bytes));
                }
                "index_cos" => {
                    eprintln!("  [init] index_cos bytes={bytes} shape={:?}", spec.shape);
                    slots.index_cos = Some((p, bytes));
                }
                "index_sin" => {
                    eprintln!("  [init] index_sin bytes={bytes} shape={:?}", spec.shape);
                    slots.index_sin = Some((p, bytes));
                }
                "ple_tmp" => slots.ple_tmp = Some((p, bytes)),
                "feat_out" => slots.feat_out = Some((p, bytes)),
                "feat_rows_out" => slots.feat_rows_out = Some((p, bytes)),
                "ple_state_rows_out" => slots.ple_state_rows_out = Some((p, bytes)),
                "gdn_rec_in" => {
                    slots.gdn_rec_in = Some((p, bytes));
                    slots.gdn_rec_in_idx = Some(i);
                }
                "gdn_rec_out" => {
                    slots.gdn_rec_out = Some((p, bytes));
                    slots.gdn_rec_out_idx = Some(i);
                }
                "gdn_conv_row0" => slots.gdn_conv_rows[0] = Some((p, bytes)),
                "gdn_conv_row1" => slots.gdn_conv_rows[1] = Some((p, bytes)),
                "gdn_conv_row2" => slots.gdn_conv_rows[2] = Some((p, bytes)),
                "gdn_conv_row3" => slots.gdn_conv_rows[3] = Some((p, bytes)),
                "gdn_conv_row4" => slots.gdn_conv_rows[4] = Some((p, bytes)),
                "gdn_conv_row5" => slots.gdn_conv_rows[5] = Some((p, bytes)),
                "gdn_conv_row6" => slots.gdn_conv_rows[6] = Some((p, bytes)),
                "gdn_conv_row7" => slots.gdn_conv_rows[7] = Some((p, bytes)),
                "cache_location" => {
                    eprintln!("  [init] cache_location bytes={bytes}");
                    slots.cache_location = Some((p, bytes));
                }
                _ => {}
            }
            p
        };
        loop_in.push(ptr);
    }
    let loop_out_sz = loop_model.outputs()[0].bytes.max(64) as usize;
    let loop_out0 = pool.alloc_cached(loop_out_sz)?;
    ctx_ref.zero(loop_out0, loop_out_sz)?;
    ctx_ref.flush_cache(loop_out0, loop_out_sz)?;
    let loop_out = vec![loop_out0];

    let head_path: PathBuf = if dflash {
        ver_head_axmodel.unwrap_or_else(|| kdir.join("verify8_head.axmodel"))
    } else {
        kdir.join("dec_head.axmodel")
    };
    let head_blob = fs::read(&head_path)?;
    let head_model = ctx_ref.load_axmodel(&head_blob)?;
    drop(head_blob);
    let head_names: Vec<String> = if dflash && head_model.inputs().len() == 15 {
        [
            "res_in",
            "mixed",
            "final_hc_norm",
            "final_hc_down",
            "final_hc_down_scale",
            "final_hc_up",
            "final_hc_up_scale",
            "lm_head",
            "lm_head_scale",
            "b_proj",
            "b_proj_scale",
            "w_scr",
            "w_scr_scale",
            "w_scr_scale2",
            "perm_table",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect()
    } else {
        manifest_names(&manifest, if dflash { "ver_head" } else { "dec_head" })
    };
    let mut head_in = Vec::with_capacity(head_model.inputs().len());
    for (i, spec) in head_model.inputs().iter().enumerate() {
        let bytes = spec.bytes.max(64) as usize;
        if i == 0 && bytes <= loop_out_sz {
            head_in.push(loop_out0);
            continue;
        }
        let name = head_names.get(i).map(String::as_str).unwrap_or("");
        if let Some(&ptr) = shared.get(name) {
            head_in.push(ptr);
            continue;
        }
        if let Some(b) = banks.get(name)
            && b.bytes as usize <= bytes
        {
            let ptr = pool.alloc_cached(bytes)?;
            stream_bank(
                ctx_ref,
                &kdir.join(&b.file),
                b.offset,
                b.bytes as usize,
                ptr,
            )?;
            head_in.push(ptr);
            continue;
        }
        let ptr = pool.alloc_cached(bytes)?;
        ctx_ref.zero(ptr, bytes)?;
        ctx_ref.flush_cache(ptr, bytes)?;
        head_in.push(ptr);
    }
    let mut head_out = Vec::with_capacity(head_model.outputs().len());
    for spec in head_model.outputs() {
        let bytes = spec.bytes.max(64) as usize;
        let ptr = pool.alloc_cached(bytes)?;
        ctx_ref.zero(ptr, bytes)?;
        ctx_ref.flush_cache(ptr, bytes)?;
        head_out.push(ptr);
    }

    let mut dfl_model = None;
    let mut dfl_in = Vec::new();
    let mut dfl_out = Vec::new();
    let mut _inj_model = None;
    let mut inj_in = Vec::new();
    let mut inj_out = Vec::new();
    if dflash {
        let pack_dir = dflash_pack.parent().unwrap_or(kdir.as_path());
        let pack_entries: Vec<(String, BankEntry)> = if dflash_pack.exists() {
            let val: serde_json::Value = serde_json::from_slice(&fs::read(&dflash_pack)?)?;
            let def_file = val
                .get("file")
                .and_then(|v| v.as_str())
                .unwrap_or("dflash2-banks-mxfp8.bin");
            let mut out = Vec::new();
            if let Some(obj) = val
                .get("banks")
                .or_else(|| val.get("tensors"))
                .and_then(|v| v.as_object())
            {
                for (name, e) in obj {
                    let file = e
                        .get("file")
                        .and_then(|v| v.as_str())
                        .unwrap_or(def_file)
                        .to_string();
                    let offset = e
                        .get("off")
                        .or_else(|| e.get("offset"))
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    let bytes = e
                        .get("bytes")
                        .or_else(|| e.get("nbytes"))
                        .or_else(|| e.get("size"))
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    if bytes > 0 {
                        out.push((
                            name.clone(),
                            BankEntry {
                                file,
                                offset,
                                bytes,
                            },
                        ));
                    }
                }
            }
            out
        } else {
            Vec::new()
        };
        let mut used = vec![false; pack_entries.len()];
        let mut bound = 0usize;
        let db = fs::read(&dfl_axmodel)?;
        let dm = ctx_ref.load_axmodel(&db)?;
        drop(db);
        for (i, spec) in dm.inputs().iter().enumerate() {
            let bytes = spec.bytes.max(64) as usize;
            let raw_bytes = spec.bytes as usize;
            let match_idx = pack_entries
                .iter()
                .enumerate()
                .find(|(idx, (n, e))| {
                    !used[*idx]
                        && !spec.name.is_empty()
                        && n == &spec.name
                        && e.bytes as usize == raw_bytes
                })
                .map(|(idx, _)| idx);
            if let Some(idx) = match_idx {
                let (_, e) = &pack_entries[idx];
                let fpath = pack_dir.join(&e.file);
                if fpath.exists() {
                    let p = pool.alloc_cached(bytes)?;
                    if raw_bytes < bytes {
                        ctx_ref.zero(p, bytes)?;
                    }
                    stream_bank(ctx_ref, &fpath, e.offset, raw_bytes, p)?;
                    if raw_bytes < bytes {
                        ctx_ref.flush_cache(p, bytes)?;
                    }
                    used[idx] = true;
                    bound += 1;
                    dfl_in.push(p);
                    continue;
                }
            }
            eprintln!(
                "  [dfl_in unbound {i:02}] name={} bytes={} shape={:?}",
                spec.name, spec.bytes, spec.shape
            );
            let ptr = if bytes > 256 * 1024 * 1024 {
                pool.alloc_uncached(bytes)?
            } else {
                let p = pool.alloc_cached(bytes)?;
                ctx_ref.zero(p, bytes)?;
                ctx_ref.flush_cache(p, bytes)?;
                p
            };
            dfl_in.push(ptr);
        }
        eprintln!(
            "  [init] dflash_pack={} bound={bound}/{} inputs={}",
            dflash_pack.display(),
            pack_entries.len(),
            dm.inputs().len()
        );
        for (idx, (name, e)) in pack_entries.iter().enumerate() {
            if !used[idx] {
                eprintln!(
                    "  [init] dflash_pack unbound: {name} file={} bytes={}",
                    e.file, e.bytes
                );
            }
        }
        for (i, sp) in dm.outputs().iter().enumerate() {
            let bytes = sp.bytes.max(64) as usize;
            let ptr = pool.alloc_cached(bytes)?;
            ctx_ref.zero(ptr, bytes)?;
            ctx_ref.flush_cache(ptr, bytes)?;
            eprintln!("  [dfl_out {i:02}] bytes={} shape={:?}", sp.bytes, sp.shape);
            dfl_out.push(ptr);
        }
        dfl_model = Some(dm);
        if dfl_inject_axmodel.exists() {
            let ib = fs::read(&dfl_inject_axmodel)?;
            let im = ctx_ref.load_axmodel(&ib)?;
            drop(ib);
            let inj_names = [
                "", "", "", "enc_norm", "fc", "fc_scale", "k_norm", "wk", "wk_scale", "wv",
                "wv_scale",
            ];
            let mut inj_bound = 0usize;
            for (i, sp) in im.inputs().iter().enumerate() {
                let bytes = sp.bytes.max(64) as usize;
                let raw_bytes = sp.bytes as usize;
                let target_name = inj_names.get(i).copied().unwrap_or("");
                let found = if !target_name.is_empty() {
                    pack_entries
                        .iter()
                        .find(|(n, e)| n == target_name && e.bytes as usize == raw_bytes)
                } else {
                    None
                };
                if let Some((_, e)) = found {
                    let fpath = pack_dir.join(&e.file);
                    if fpath.exists() {
                        let p = pool.alloc_cached(bytes)?;
                        if raw_bytes < bytes {
                            ctx_ref.zero(p, bytes)?;
                        }
                        stream_bank(ctx_ref, &fpath, e.offset, raw_bytes, p)?;
                        if raw_bytes < bytes {
                            ctx_ref.flush_cache(p, bytes)?;
                        }
                        inj_bound += 1;
                        inj_in.push(p);
                        continue;
                    }
                }
                let p = pool.alloc_cached(bytes)?;
                ctx_ref.zero(p, bytes)?;
                ctx_ref.flush_cache(p, bytes)?;
                inj_in.push(p);
            }
            for sp in im.outputs() {
                let bytes = sp.bytes.max(64) as usize;
                let p = pool.alloc_cached(bytes)?;
                ctx_ref.zero(p, bytes)?;
                ctx_ref.flush_cache(p, bytes)?;
                inj_out.push(p);
            }
            eprintln!(
                "  [init] dfl_inject={} bound={inj_bound}/8 inputs={} outputs={}",
                dfl_inject_axmodel.display(),
                im.inputs().len(),
                im.outputs().len()
            );
            _inj_model = Some(im);
        }
    }

    let rope_bytes = rope.len();
    let gguf_file = gguf_path.as_ref().and_then(|p| fs::File::open(p).ok());
    let mut engine = Engine {
        ctx: ctx_ref.clone(),
        dflash,
        state_active_zero,
        diag,
        dflash_trace,
        rope,
        ple,
        gguf_file,
        slots,
        loop_model,
        loop_in,
        loop_out,
        head_model,
        head_in,
        head_out,
        dfl_model,
        dfl_in,
        dfl_out,
        inj_model: None,
        inj_in,
        inj_out,
        ver_probe,
        _pool: pool,
    };

    let mode = if dflash { "dflash" } else { "decode" };
    let bind_addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&bind_addr)?;
    eprintln!(
        "ax8860_serve ready on http://{bind_addr} mode={mode} vocab={vocab_size} rope_bytes={rope_bytes} gguf_embd={has_gguf} ple={has_ple} load={:.2}s",
        t_load.elapsed().as_secs_f64()
    );

    let mut req_total = 0u64;
    let mut tok_total = 0u64;
    let mut last_round_ms = 0.0f64;
    let mut last_tps = 0.0f64;

    for conn in listener.incoming() {
        let Ok(mut stream) = conn else {
            continue;
        };
        let _ = stream.set_nodelay(true);
        let Ok((method, path, body)) = read_http_request(&mut stream) else {
            continue;
        };
        match (method.as_str(), path.as_str()) {
            ("GET", "/health") => {
                let resp = format!(
                    "{{\"status\":\"ok\",\"backend\":\"ax8860\",\"model\":\"qwen4-35b-a3b-nvfp4\",\"mode\":\"{mode}\",\"vocab\":{vocab_size},\"rope_bytes\":{rope_bytes},\"gguf_embd\":{has_gguf}}}"
                );
                let _ = write_http(&mut stream, "200 OK", "application/json", &resp);
            }
            ("GET", "/v1/models") => {
                let resp = "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b-nvfp4\",\"object\":\"model\",\"owned_by\":\"tessera-ax8860\"}]}";
                let _ = write_http(&mut stream, "200 OK", "application/json", resp);
            }
            ("GET", "/metrics") => {
                let resp = format!(
                    "ax8860_requests_total {req_total}\nax8860_tokens_total {tok_total}\nax8860_last_round_ms {last_round_ms:.3}\nax8860_last_tok_per_sec {last_tps:.2}\n"
                );
                let _ = write_http(&mut stream, "200 OK", "text/plain", &resp);
            }
            ("POST", "/tokenize") => {
                let req: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
                let text = req
                    .get("content")
                    .or_else(|| req.get("prompt"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let tokens = vocab.encode(text);
                let resp = serde_json::json!({ "tokens": tokens }).to_string();
                let _ = write_http(&mut stream, "200 OK", "application/json", &resp);
            }
            ("POST", "/v1/chat/completions") => {
                let req: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
                let max_tokens = req
                    .get("max_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(16)
                    .max(1) as usize;
                let stream_mode = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                let prompt_ids = encode_chat_prompt(&req, &vocab);
                engine.reset_state()?;
                let mut pos = 0i32;
                let mut cur_tok = BOS_TOKEN_ID;
                let step_inc = if dflash { 8i32 } else { 1i32 };
                let mut history: Vec<u32> = Vec::with_capacity(prompt_ids.len() + max_tokens);

                const MASK_TOKEN_ID: u32 = 248_077;
                let mut prev_accepted = 0usize;
                if prompt_ids.len() > 1 {
                    let pre = &prompt_ids[..prompt_ids.len() - 1];
                    if dflash {
                        for chunk in pre.chunks(1) {
                            history.extend_from_slice(chunk);
                            engine.prefill_batch(pos, pos + 1, chunk, &history, prev_accepted)?;
                            let q = chunk.len();
                            engine.commit_verify_state(pos, q)?;
                            let last = *chunk.last().unwrap_or(&BOS_TOKEN_ID);
                            let _ = engine.run_dflash_draft(pos, q, last, MASK_TOKEN_ID)?;
                            pos += q as i32;
                            prev_accepted = q;
                        }
                    } else {
                        for &pt in pre {
                            history.push(pt);
                            let (_, _) = engine.step(pos, pos + 1, pt, &history)?;
                            pos += 1;
                            prev_accepted = 1;
                        }
                    }
                    cur_tok = *prompt_ids.last().unwrap_or(&BOS_TOKEN_ID);
                } else if let Some(&first) = prompt_ids.first() {
                    cur_tok = first;
                }

                if stream_mode {
                    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.flush();
                }

                let mut total_ms = 0.0f64;
                let mut ids = Vec::with_capacity(max_tokens);
                let mut hit_eos = false;
                let mut round_idx = 0usize;
                let mut next_draft = [MASK_TOKEN_ID; 7];
                while ids.len() < max_tokens && !hit_eos {
                    let (ms, accepted_toks) = if dflash {
                        let mut draft = [MASK_TOKEN_ID; 8];
                        draft[0] = cur_tok;
                        draft[1..8].copy_from_slice(&next_draft);
                        for &dt in &draft {
                            history.push(dt);
                        }
                        let (ms, verify_ids) =
                            engine.step_batch(pos, pos + 1, &draft, &history, prev_accepted)?;
                        history.truncate(history.len().saturating_sub(8));
                        let mut accepted = Vec::with_capacity(8);
                        let first = verify_ids[0].max(0) as u32;
                        accepted.push(first);
                        for k in 1..verify_ids.len().min(8) {
                            if draft[k] == verify_ids[k - 1].max(0) as u32 {
                                accepted.push(verify_ids[k].max(0) as u32);
                            } else {
                                break;
                            }
                        }
                        let n_acc = accepted.len();
                        let new_anchor = accepted[n_acc - 1];
                        prev_accepted = n_acc;
                        engine.commit_verify_state(pos, n_acc)?;
                        let t_dfl = Instant::now();
                        next_draft =
                            engine.run_dflash_draft(pos, n_acc, new_anchor, MASK_TOKEN_ID)?;
                        let ms = ms + t_dfl.elapsed().as_secs_f64() * 1e3;
                        if engine.dflash_trace {
                            let s0 = engine.read_draft_score0();
                            let v4: Vec<i32> = verify_ids.iter().copied().take(4).collect();
                            let d4: &[u32] = &draft[..4];
                            eprintln!(
                                "  [trace] round={round_idx} pos={pos} acc={n_acc}/8 tok={new_anchor} score={s0:.2} ver={v4:?} draft={d4:?}"
                            );
                        } else if round_idx <= 3 {
                            eprintln!(
                                "  [dflash] round={round_idx} draft={draft:?} ver={verify_ids:?}"
                            );
                        }
                        eprintln!(
                            "  [dflash] round={round_idx} pos={pos} accepted={n_acc}/8 ms={ms:.2}"
                        );
                        round_idx += 1;
                        (ms, accepted)
                    } else {
                        history.push(cur_tok);
                        let (ms, next_id) = engine.step(pos, pos + 1, cur_tok, &history)?;
                        (ms, vec![next_id.max(0) as u32])
                    };
                    total_ms += ms;
                    let n_acc = accepted_toks.len();
                    for (idx, next_u) in accepted_toks.into_iter().enumerate() {
                        if ids.len() >= max_tokens {
                            break;
                        }
                        if next_u == EOS_TOKEN_ID || next_u == IM_END_ID || next_u == BOS_TOKEN_ID {
                            hit_eos = true;
                            break;
                        }
                        if dflash {
                            if idx == 0 {
                                history.push(cur_tok);
                            }
                            if idx + 1 < n_acc {
                                history.push(next_u);
                            }
                        }
                        ids.push(next_u);
                        if stream_mode {
                            let piece = if vocab_size > 0 {
                                vocab.decode(&[next_u])
                            } else {
                                format!(" {next_u}")
                            };
                            let chunk = serde_json::json!({
                                "id": "chatcmpl-ax8860",
                                "object": "chat.completion.chunk",
                                "model": "qwen4-35b-a3b-nvfp4",
                                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": null}]
                            })
                            .to_string();
                            if stream
                                .write_all(format!("data: {chunk}\n\n").as_bytes())
                                .is_err()
                            {
                                hit_eos = true;
                                break;
                            }
                            let _ = stream.flush();
                        }
                        cur_tok = next_u;
                    }
                    pos += if dflash { n_acc as i32 } else { step_inc };
                }
                let n_gen = ids.len().max(1);
                let round_ms = total_ms / (n_gen as f64);
                let tps = (n_gen as f64) * 1e3 / total_ms.max(0.001);
                req_total += 1;
                tok_total += n_gen as u64;
                last_round_ms = round_ms;
                last_tps = tps;
                if stream_mode {
                    let done_chunk = serde_json::json!({
                        "id": "chatcmpl-ax8860",
                        "object": "chat.completion.chunk",
                        "model": "qwen4-35b-a3b-nvfp4",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": prompt_ids.len(), "completion_tokens": n_gen, "total_tokens": prompt_ids.len() + n_gen},
                        "timings": {"predicted_n": n_gen, "predicted_ms": total_ms, "predicted_per_second": tps, "round_ms": round_ms}
                    })
                    .to_string();
                    let _ = stream
                        .write_all(format!("data: {done_chunk}\n\ndata: [DONE]\n\n").as_bytes());
                    let _ = stream.flush();
                } else {
                    let text = if vocab_size > 0 {
                        vocab.decode(&ids)
                    } else {
                        format!(
                            "ax8860:{mode}:tokens={n_gen}:last_id={}",
                            ids.last().copied().unwrap_or(0)
                        )
                    };
                    let resp = serde_json::json!({
                        "id": "chatcmpl-ax8860",
                        "object": "chat.completion",
                        "model": "qwen4-35b-a3b-nvfp4",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                        "token_ids": ids,
                        "usage": {"prompt_tokens": prompt_ids.len(), "completion_tokens": n_gen, "total_tokens": prompt_ids.len() + n_gen},
                        "timings": {"predicted_n": n_gen, "predicted_ms": total_ms, "predicted_per_second": tps, "round_ms": round_ms}
                    })
                    .to_string();
                    let _ = write_http(&mut stream, "200 OK", "application/json", &resp);
                }
            }
            _ => {
                let _ = write_http(
                    &mut stream,
                    "404 Not Found",
                    "application/json",
                    "{\"error\":\"not found\"}",
                );
            }
        }
    }
    Ok(())
}

#[cfg(not(all(feature = "ax8860", target_os = "linux")))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    Err("rebuild on Linux with --features ax8860".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run()
}
