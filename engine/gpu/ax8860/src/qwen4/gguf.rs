//! GGUF v3 reader, NVFP4 packing, and PLE reader.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

pub(crate) const TYPE_F32: u32 = 0;
pub(crate) const TYPE_F16: u32 = 1;
pub(crate) const TYPE_Q8_0: u32 = 8;
pub(crate) const TYPE_BF16: u32 = 30;
pub(crate) const TYPE_NVFP4: u32 = 40;

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let (mut m, mut e) = (mant, 127 - 14);
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            f32::from_bits(sign | (e << 23) | ((m & 0x03ff) << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xff << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

#[inline]
pub(crate) fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x007f_ffff;
    if exp > 15 {
        return sign | 0x7bff;
    }
    if exp < -24 {
        return sign;
    }
    if exp < -14 {
        let shift = (-14 - exp) as u32;
        return sign | (((mant | 0x0080_0000) >> (shift + 13)) as u16);
    }
    let e = ((exp + 15) as u16) << 10;
    let round = (mant + 0x0000_1000) >> 13;
    if round >= 0x0400 {
        sign | (e + 0x0400)
    } else {
        sign | e | (round as u16)
    }
}

#[inline]
pub fn fp8_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        if mant == 0.0 {
            0.0 * sign
        } else {
            sign * (mant / 8.0) * 2.0f32.powi(-6)
        }
    } else if exp == 15 && mant == 7.0 {
        f32::NAN
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

#[inline]
pub fn f32_to_fp8(x: f32) -> u8 {
    if x.is_nan() || x <= 0.0 {
        return 0;
    }
    if x >= 448.0 {
        return 0x7e;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x007f_ffff;
    if exp < -9 {
        return 0;
    }
    if exp < -6 {
        return ((x * 512.0).round() as u32).min(7) as u8;
    }
    let mut ee = (exp + 7) as u32;
    let ms = mant >> 20;
    let rem = mant & 0x000f_ffff;
    let mut m = ms + u32::from(rem > 0x0008_0000 || (rem == 0x0008_0000 && (ms & 1) == 1));
    if m >= 8 {
        m = 0;
        ee += 1;
    }
    if ee > 15 || (ee == 15 && m >= 7) {
        0x7e
    } else {
        ((ee << 3) | m) as u8
    }
}

#[inline]
pub fn quant_fp4(v: f32) -> u8 {
    let sign = if v < 0.0 { 8u8 } else { 0u8 };
    let a = v.abs();
    let mag = if a < 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a < 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a < 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a < 5.0 {
        6
    } else {
        7
    };
    sign | mag
}

/// Computes max absolute value across a BF16 slice.
pub(crate) fn max_abs_bf16(src: &[u16], threads: usize) -> f32 {
    let nt = threads.clamp(1, 16);
    if nt <= 1 || src.len() < 131_072 {
        let mut m = 0.0f32;
        for &u in src {
            m = m.max(bf16_to_f32(u).abs());
        }
        return m;
    }
    let chunk = src.len().div_ceil(nt);
    let mut local = vec![0.0f32; nt];
    std::thread::scope(|sc| {
        for (t, slot) in local.iter_mut().enumerate() {
            let i0 = t * chunk;
            if i0 >= src.len() {
                break;
            }
            let slice = &src[i0..(i0 + chunk).min(src.len())];
            sc.spawn(move || {
                let mut m = 0.0f32;
                for &u in slice {
                    m = m.max(bf16_to_f32(u).abs());
                }
                *slot = m;
            });
        }
    });
    local.into_iter().fold(0.0f32, f32::max)
}

fn quant_group16(vals: &[f32; 16], gs: f32, inv_g: f32, w_dst: &mut [u8]) -> u8 {
    let mut gmax = 0.0f32;
    for &v in vals {
        gmax = gmax.max(v.abs());
    }
    let sf8 = f32_to_fp8((gmax / 6.0) * inv_g);
    let seff = fp8_to_f32(sf8) * gs;
    if seff > 0.0 {
        let inv_s = 1.0 / seff;
        for j in 0..8 {
            let lo = quant_fp4(vals[2 * j] * inv_s);
            let hi = quant_fp4(vals[2 * j + 1] * inv_s);
            w_dst[j] = lo | (hi << 4);
        }
    } else {
        w_dst[..8].fill(0);
    }
    sf8
}

/// Quantizes BF16 rows into AX8860P NVFP4 weight and scale slabs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_bf16_nvfp4(
    src: &[u16],
    rows: usize,
    k: usize,
    pad_rows: usize,
    pad_k: usize,
    gs: f32,
    w_out: &mut [u8],
    s_out: &mut [u8],
    threads: usize,
) {
    let w_stride = pad_k / 2;
    let s_stride = pad_k.next_multiple_of(512) / 16;
    let active = k / 16;
    let inv_g = 1.0 / gs;
    let nt = threads.clamp(1, 16).min(rows.max(1));
    let per = rows.div_ceil(nt);
    std::thread::scope(|sc| {
        let mut w_rem = &mut w_out[..rows * w_stride];
        let mut s_rem = &mut s_out[..rows * s_stride];
        for t in 0..nt {
            let r0 = t * per;
            if r0 >= rows {
                break;
            }
            let r1 = (r0 + per).min(rows);
            let cnt = r1 - r0;
            let (wp, wn) = w_rem.split_at_mut(cnt * w_stride);
            let (sp, sn) = s_rem.split_at_mut(cnt * s_stride);
            (w_rem, s_rem) = (wn, sn);
            let part = &src[r0 * k..r1 * k];
            sc.spawn(move || {
                for r in 0..cnt {
                    let srow = &part[r * k..(r + 1) * k];
                    let wr = &mut wp[r * w_stride..(r + 1) * w_stride];
                    let sr = &mut sp[r * s_stride..(r + 1) * s_stride];
                    for g in 0..active {
                        let mut vals = [0.0f32; 16];
                        for j in 0..16 {
                            vals[j] = bf16_to_f32(srow[g * 16 + j]);
                        }
                        sr[g] = quant_group16(&vals, gs, inv_g, &mut wr[g * 8..(g + 1) * 8]);
                    }
                    sr[active..s_stride].fill(0);
                    wr[active * 8..w_stride].fill(0);
                }
            });
        }
    });
    if pad_rows > rows {
        w_out[rows * w_stride..pad_rows * w_stride].fill(0);
        s_out[rows * s_stride..pad_rows * s_stride].fill(0);
    }
}

/// Quantizes F32 rows into AX8860P OCP MXFP8 slabs.
pub fn pack_f32_mxfp8(
    mat: &[f32],
    nr: usize,
    nc: usize,
    pad_rows: usize,
    pad_k: usize,
    w_out: &mut [u8],
    s_out: &mut [u8],
) {
    let k_groups = pad_k / 16;
    w_out[..pad_rows * pad_k].fill(0);
    s_out[..pad_rows * k_groups].fill(0x7f);
    for r in 0..nr {
        let tile = r / 128;
        let o = r % 128;
        let src = &mat[r * nc..(r + 1) * nc];
        let w_row = &mut w_out[r * pad_k..(r + 1) * pad_k];
        let n_grp = nc.div_ceil(16);
        for kb in 0..n_grp {
            let c0 = kb * 16;
            let c1 = (c0 + 16).min(nc);
            let mut amax = 0.0f32;
            for &v in &src[c0..c1] {
                amax = amax.max(v.abs());
            }
            if amax == 0.0 {
                continue;
            }
            let need = amax / 448.0;
            let bits = need.to_bits();
            let mut exp = ((bits >> 23) & 0xff) as i32 - 127;
            if (bits & 0x007f_ffff) != 0 {
                exp += 1;
            }
            let eb = (exp + 127).clamp(1, 254) as u8;
            let inv = 1.0 / f32::from_bits(u32::from(eb) << 23);
            s_out[(tile * k_groups + kb) * 128 + o] = eb;
            for c in c0..c1 {
                let v = src[c] * inv;
                w_row[c] = if v < 0.0 {
                    0x80 | f32_to_fp8(-v)
                } else {
                    f32_to_fp8(v)
                };
            }
        }
    }
}

/// Quantizes F32 rows into AX8860P NVFP4 weight and scale slabs.
#[allow(clippy::too_many_arguments)]
pub fn pack_f32_nvfp4(
    src: &[f32],
    rows: usize,
    k: usize,
    pad_rows: usize,
    pad_k: usize,
    gs: f32,
    w_out: &mut [u8],
    s_out: &mut [u8],
) {
    let w_stride = pad_k / 2;
    let s_stride = pad_k.next_multiple_of(512) / 16;
    let active = k / 16;
    let inv_g = 1.0 / gs;
    for r in 0..rows {
        let srow = &src[r * k..(r + 1) * k];
        let wr = &mut w_out[r * w_stride..(r + 1) * w_stride];
        let sr = &mut s_out[r * s_stride..(r + 1) * s_stride];
        for g in 0..active {
            let mut vals = [0.0f32; 16];
            vals.copy_from_slice(&srow[g * 16..g * 16 + 16]);
            sr[g] = quant_group16(&vals, gs, inv_g, &mut wr[g * 8..(g + 1) * 8]);
        }
        sr[active..s_stride].fill(0);
        wr[active * 8..w_stride].fill(0);
    }
    if pad_rows > rows {
        w_out[rows * w_stride..pad_rows * w_stride].fill(0);
        s_out[rows * s_stride..pad_rows * s_stride].fill(0);
    }
}

/// Unpacks GGML type 40 blocks into interleaved AX8860P NVFP4 buffers.
pub(crate) fn unpack_nvfp4(raw: &[u8], w_out: &mut [u8], s_out: &mut [u8]) {
    let n_blocks = raw.len() / 36;
    assert_eq!(raw.len(), n_blocks * 36);
    assert_eq!(w_out.len(), n_blocks * 32);
    assert_eq!(s_out.len(), n_blocks * 4);
    for blk in 0..n_blocks {
        let src = &raw[blk * 36..(blk + 1) * 36];
        s_out[blk * 4..(blk + 1) * 4].copy_from_slice(&src[0..4]);
        let qs = &src[4..36];
        let w_dst = &mut w_out[blk * 32..(blk + 1) * 32];
        for sb in 0..4 {
            let b = &qs[sb * 8..(sb + 1) * 8];
            let o = &mut w_dst[sb * 8..(sb + 1) * 8];
            for j in 0..4 {
                o[j] = (b[2 * j] & 0x0f) | ((b[2 * j + 1] & 0x0f) << 4);
                o[4 + j] = (b[2 * j] >> 4) | (b[2 * j + 1] & 0xf0);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum GgufVal {
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
    I64(i64),
    F64(f64),
    U32Arr(Vec<u32>),
    I32Arr(Vec<i32>),
    I64Arr(Vec<i64>),
    StrArr(Vec<String>),
    Skipped,
}

#[derive(Clone, Debug)]
pub(crate) struct TensorInfo {
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub abs_offset: u64,
    pub byte_len: usize,
}

enum Backing {
    #[cfg(unix)]
    Mmap(*const u8, usize),
    #[cfg(not(unix))]
    Owned(Vec<u8>),
}

#[cfg(unix)]
impl Drop for Backing {
    fn drop(&mut self) {
        let Self::Mmap(ptr, len) = *self;
        if !ptr.is_null() && len > 0 {
            unsafe {
                libc::munmap(ptr as *mut libc::c_void, len);
            }
        }
    }
}

pub struct GgufFile {
    pub(crate) file: File,
    backing: Backing,
    pub(crate) kv: HashMap<String, GgufVal>,
    pub(crate) tensors: HashMap<String, TensorInfo>,
}

unsafe impl Send for GgufFile {}
unsafe impl Sync for GgufFile {}

fn read_bytes<const N: usize, R: Read>(r: &mut R) -> Result<[u8; N], String> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)
        .map_err(|e| format!("gguf read: {e}"))?;
    Ok(b)
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    Ok(u32::from_le_bytes(read_bytes::<4, _>(r)?))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    Ok(u64::from_le_bytes(read_bytes::<8, _>(r)?))
}

fn read_str<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)
        .map_err(|e| format!("gguf str({len}): {e}"))?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn fixed_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn skip_val<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<(), String> {
    if let Some(sz) = fixed_size(vtype) {
        return r
            .seek_relative(sz as i64)
            .map_err(|e| format!("gguf skip: {e}"));
    }
    match vtype {
        8 => {
            let len = read_u64(r)?;
            r.seek_relative(len as i64)
                .map_err(|e| format!("gguf skip str: {e}"))
        }
        9 => {
            let et = read_u32(r)?;
            let count = read_u64(r)?;
            if let Some(sz) = fixed_size(et) {
                r.seek_relative((count * sz) as i64)
                    .map_err(|e| format!("gguf skip arr: {e}"))
            } else {
                for _ in 0..count {
                    skip_val(r, et)?;
                }
                Ok(())
            }
        }
        other => Err(format!("unknown gguf vtype {other}")),
    }
}

fn tensor_bytes_len(dims: &[u64], ggml_type: u32) -> Result<usize, String> {
    let n_elem: u64 = dims.iter().copied().product();
    let bytes = match ggml_type {
        TYPE_F32 => n_elem * 4,
        TYPE_F16 | TYPE_BF16 => n_elem * 2,
        TYPE_Q8_0 => (n_elem / 32) * 34,
        TYPE_NVFP4 => (n_elem / 64) * 36,
        other => return Err(format!("unsupported ggml_type {other}")),
    };
    Ok(bytes as usize)
}

fn read_array<R: Read + Seek>(
    r: &mut R,
    et: u32,
    count: usize,
    keep_str: bool,
) -> Result<GgufVal, String> {
    if count <= 256 || keep_str {
        match et {
            4 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(read_u32(r)?);
                }
                return Ok(GgufVal::U32Arr(v));
            }
            5 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(i32::from_le_bytes(read_bytes::<4, _>(r)?));
                }
                return Ok(GgufVal::I32Arr(v));
            }
            10 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(read_u64(r)? as i64);
                }
                return Ok(GgufVal::I64Arr(v));
            }
            11 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(i64::from_le_bytes(read_bytes::<8, _>(r)?));
                }
                return Ok(GgufVal::I64Arr(v));
            }
            8 if keep_str => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(read_str(r)?);
                }
                return Ok(GgufVal::StrArr(v));
            }
            _ => {}
        }
    }
    if let Some(sz) = fixed_size(et) {
        r.seek_relative((count as u64 * sz) as i64)
            .map_err(|e| e.to_string())?;
    } else {
        for _ in 0..count {
            skip_val(r, et)?;
        }
    }
    Ok(GgufVal::Skipped)
}

impl GgufFile {
    pub fn open(path: &Path, load_tok_kv: bool) -> Result<Self, String> {
        #[cfg_attr(unix, allow(unused_mut))]
        let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        #[cfg(unix)]
        let backing = {
            use std::os::unix::io::AsRawFd;
            let len = file.metadata().map_err(|e| format!("stat: {e}"))?.len() as usize;
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(format!("mmap failed: {}", std::io::Error::last_os_error()));
            }
            Backing::Mmap(ptr.cast::<u8>(), len)
        };
        #[cfg(not(unix))]
        let backing = {
            let mut data = Vec::new();
            file.read_to_end(&mut data)
                .map_err(|e| format!("read: {e}"))?;
            file.rewind().map_err(|e| format!("rewind: {e}"))?;
            Backing::Owned(data)
        };

        let mut r = BufReader::with_capacity(512 * 1024, &file);
        if &read_bytes::<4, _>(&mut r)? != b"GGUF" {
            return Err("not a GGUF file".into());
        }
        let version = read_u32(&mut r)?;
        if version != 2 && version != 3 {
            return Err(format!("unsupported GGUF version {version}"));
        }
        let n_tensors = read_u64(&mut r)? as usize;
        let n_kv = read_u64(&mut r)? as usize;
        let mut kv = HashMap::with_capacity(n_kv);
        let mut alignment = 32u64;

        for _ in 0..n_kv {
            let key = read_str(&mut r)?;
            let vtype = read_u32(&mut r)?;
            let keep = load_tok_kv
                && matches!(
                    key.as_str(),
                    "tokenizer.ggml.tokens" | "tokenizer.ggml.merges" | "tokenizer.ggml.token_type"
                );
            let val = match vtype {
                0 | 1 | 7 => {
                    let _ = read_bytes::<1, _>(&mut r)?;
                    GgufVal::Skipped
                }
                2 | 3 => {
                    let _ = read_bytes::<2, _>(&mut r)?;
                    GgufVal::Skipped
                }
                4 => {
                    let v = read_u32(&mut r)?;
                    if key == "general.alignment" {
                        alignment = u64::from(v).max(1);
                    }
                    GgufVal::U32(v)
                }
                5 => GgufVal::I32(i32::from_le_bytes(read_bytes::<4, _>(&mut r)?)),
                6 => GgufVal::F32(f32::from_le_bytes(read_bytes::<4, _>(&mut r)?)),
                8 => {
                    skip_val(&mut r, 8)?;
                    GgufVal::Skipped
                }
                9 => {
                    let et = read_u32(&mut r)?;
                    let cnt = read_u64(&mut r)? as usize;
                    read_array(&mut r, et, cnt, keep)?
                }
                10 => {
                    let v = read_u64(&mut r)?;
                    if key == "general.alignment" {
                        alignment = v.max(1);
                    }
                    GgufVal::U64(v)
                }
                11 => GgufVal::I64(i64::from_le_bytes(read_bytes::<8, _>(&mut r)?)),
                12 => GgufVal::F64(f64::from_le_bytes(read_bytes::<8, _>(&mut r)?)),
                other => return Err(format!("unknown gguf kv type {other}")),
            };
            kv.insert(key, val);
        }

        let mut raw_t = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = read_str(&mut r)?;
            let nd = read_u32(&mut r)? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(read_u64(&mut r)?);
            }
            let ggml_type = read_u32(&mut r)?;
            let rel_off = read_u64(&mut r)?;
            let byte_len = tensor_bytes_len(&dims, ggml_type)?;
            raw_t.push((name, dims, ggml_type, rel_off, byte_len));
        }
        let data_start = r
            .stream_position()
            .map_err(|e| e.to_string())?
            .div_ceil(alignment)
            * alignment;
        drop(r);

        let mut tensors = HashMap::with_capacity(n_tensors);
        for (name, dims, ggml_type, rel_off, byte_len) in raw_t {
            tensors.insert(
                name,
                TensorInfo {
                    dims,
                    ggml_type,
                    abs_offset: data_start + rel_off,
                    byte_len,
                },
            );
        }
        Ok(Self {
            file,
            backing,
            kv,
            tensors,
        })
    }

    fn raw_slice(&self) -> &[u8] {
        match &self.backing {
            #[cfg(unix)]
            Backing::Mmap(ptr, len) => unsafe { std::slice::from_raw_parts(*ptr, *len) },
            #[cfg(not(unix))]
            Backing::Owned(v) => v.as_slice(),
        }
    }

    pub(crate) fn tensor(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("missing GGUF tensor {name}"))
    }

    pub(crate) fn tensor_bytes(&self, name: &str) -> Result<&[u8], String> {
        let t = self.tensor(name)?;
        let off = t.abs_offset as usize;
        let end = off
            .checked_add(t.byte_len)
            .ok_or_else(|| format!("tensor {name} overflow"))?;
        let data = self.raw_slice();
        if end > data.len() {
            return Err(format!("tensor {name} exceeds file size"));
        }
        Ok(&data[off..end])
    }

    pub(crate) fn tensor_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self.tensor(name)?;
        let bytes = self.tensor_bytes(name)?;
        match t.ggml_type {
            TYPE_F32 => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()),
            TYPE_BF16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
                .collect()),
            other => Err(format!("tensor {name} expected F32/BF16, got {other}")),
        }
    }

    pub(crate) fn tensor_bf16(&self, name: &str) -> Result<&[u16], String> {
        let t = self.tensor(name)?;
        if t.ggml_type != TYPE_BF16 {
            return Err(format!(
                "tensor {name} expected BF16(30), got {}",
                t.ggml_type
            ));
        }
        let bytes = self.tensor_bytes(name)?;
        if !(bytes.as_ptr() as usize).is_multiple_of(2) {
            return Err(format!("tensor {name} unaligned for u16"));
        }
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<u16>(), bytes.len() / 2) })
    }

    pub(crate) fn kv_u64(&self, key: &str, default: u64) -> u64 {
        match self.kv.get(key) {
            Some(GgufVal::U32(v)) => u64::from(*v),
            Some(GgufVal::U64(v)) => *v,
            Some(GgufVal::I32(v)) => *v as u64,
            Some(GgufVal::I64(v)) => *v as u64,
            _ => default,
        }
    }

    pub(crate) fn kv_f32(&self, key: &str, default: f32) -> f32 {
        match self.kv.get(key) {
            Some(GgufVal::F32(v)) => *v,
            Some(GgufVal::F64(v)) => *v as f32,
            _ => default,
        }
    }

    pub(crate) fn kv_i64_arr(&self, key: &str) -> Result<Vec<i64>, String> {
        match self.kv.get(key) {
            Some(GgufVal::I64Arr(v)) => Ok(v.clone()),
            Some(GgufVal::I32Arr(v)) => Ok(v.iter().map(|&x| i64::from(x)).collect()),
            Some(GgufVal::U32Arr(v)) => Ok(v.iter().map(|&x| i64::from(x)).collect()),
            _ => Err(format!("missing i64 array KV {key}")),
        }
    }
}

/// On-demand Q8_0 PLE n-gram reader from GGUF.
pub(crate) struct PleReader {
    abs_offset: u64,
    rows: u64,
    row_dim: usize,
    multipliers: Vec<i64>,
    offsets: Vec<i64>,
    vocab_sizes: Vec<i64>,
    pad_token: i32,
}

fn read_at_exact(file: &File, buf: &mut [u8], off: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, off)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            let n = file.seek_read(&mut buf[done..], off + done as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "eof",
                ));
            }
            done += n;
        }
        Ok(())
    }
}

impl PleReader {
    pub(crate) fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let t = gguf.tensor("per_layer_token_embd.weight")?;
        if t.ggml_type != TYPE_Q8_0 {
            return Err(format!("expected Q8_0 PLE tensor, got {}", t.ggml_type));
        }
        Ok(Self {
            abs_offset: t.abs_offset,
            rows: t.dims[1],
            row_dim: t.dims[0] as usize,
            multipliers: gguf.kv_i64_arr("qwen4exp.ple.layer_multipliers")?,
            offsets: gguf.kv_i64_arr("qwen4exp.ple.head_offsets")?,
            vocab_sizes: gguf.kv_i64_arr("qwen4exp.ple.head_vocab_sizes")?,
            pad_token: gguf.kv_u64("qwen4exp.ple.eos_token_id", 248_044) as i32,
        })
    }

    pub(crate) fn lookup(
        &self,
        file: &File,
        history: &[u32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let heads = self.offsets.len();
        let per = heads / (self.multipliers.len() - 1);
        let row_bytes = (self.row_dim / 32) * 34;
        let mut buf = vec![0u8; row_bytes];
        let mut mix = 0i64;
        let mut ended = false;
        for (j, &mj) in self.multipliers.iter().enumerate() {
            let raw: i32 = match history.len().checked_sub(j + 1) {
                Some(at) if !ended => history[at] as i32,
                _ => self.pad_token,
            };
            if j > 0 && raw == self.pad_token {
                ended = true;
            }
            mix ^= i64::from(raw).wrapping_mul(mj);
            if j == 0 {
                continue;
            }
            for h in (j - 1) * per..j * per {
                let row_id = (mix.rem_euclid(self.vocab_sizes[h]) + self.offsets[h]) as u64;
                if row_id >= self.rows {
                    return Err(format!("PLE row_id {row_id} >= {}", self.rows));
                }
                let off = self.abs_offset + row_id * (row_bytes as u64);
                read_at_exact(file, &mut buf, off).map_err(|e| format!("PLE read: {e}"))?;
                let dst = &mut out[h * self.row_dim..(h + 1) * self.row_dim];
                let mut idx = 0usize;
                for blk in buf.as_chunks::<34>().0 {
                    let sc = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for &qb in &blk[2..34] {
                        dst[idx] = f32::from(qb as i8) * sc;
                        idx += 1;
                    }
                }
            }
        }
        Ok(())
    }
}
