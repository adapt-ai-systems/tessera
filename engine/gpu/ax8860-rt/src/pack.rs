//! Shared AX8860P NVFP4, ModelOpt, OCP MXFP8, BF16, and TP=N packers.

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
pub fn f32_to_f16(x: f32) -> u16 {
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

/// Decodes an OCP UE8M0 power-of-two exponent byte to FP32.
#[inline]
pub fn ue8m0_f32(b: u8) -> f32 {
    if b == 0xff {
        0.0
    } else if b == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits(u32::from(b) << 23)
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

/// Computes max absolute value across a BF16 slice in parallel.
pub fn max_abs_bf16(src: &[u16], threads: usize) -> f32 {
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
pub fn pack_bf16_nvfp4(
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
pub fn unpack_nvfp4(raw: &[u8], w_out: &mut [u8], s_out: &mut [u8]) {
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

/// Packs one ModelOpt NVFP4 slab with 8-lane beat scale replication.
pub fn pack_modelopt_nvfp4(
    w_raw: &[u8],
    s_raw: &[u8],
    scale2: f32,
    rows: usize,
    k: usize,
) -> (Vec<u8>, Vec<u8>, [f32; 8]) {
    let pad_k = k.next_multiple_of(512);
    let w_src_row = k / 2;
    let w_dst_row = pad_k / 2;
    let s_src_row = k / 16;
    let s_dst_row = pad_k / 16;
    let mut w_out = vec![0u8; rows * w_dst_row];
    let mut s_out = vec![0u8; rows * s_dst_row];
    for r in 0..rows {
        w_out[r * w_dst_row..r * w_dst_row + w_src_row]
            .copy_from_slice(&w_raw[r * w_src_row..(r + 1) * w_src_row]);
        s_out[r * s_dst_row..r * s_dst_row + s_src_row]
            .copy_from_slice(&s_raw[r * s_src_row..(r + 1) * s_src_row]);
    }
    (w_out, s_out, [scale2; 8])
}

/// Requantizes an OCP MXFP8 (`UE8M0` per 32) matrix.
pub fn pack_ocp_mxfp8(
    w_fp8: &[u8],
    s_ue8m0: &[u8],
    rows: usize,
    k: usize,
    pad_rows: usize,
    pad_k: usize,
    threads: usize,
) -> (Vec<u8>, Vec<u8>, f32) {
    let mut bf16 = vec![0u16; rows * k];
    let g_per_row = k / 32;
    for r in 0..rows {
        for g in 0..g_per_row {
            let sc = ue8m0_f32(s_ue8m0[r * g_per_row + g]);
            let base = r * k + g * 32;
            for j in 0..32 {
                bf16[base + j] = f32_to_bf16(fp8_to_f32(w_fp8[base + j]) * sc);
            }
        }
    }
    let amax = max_abs_bf16(&bf16, threads);
    let gs = (amax / (6.0 * 448.0)).max(1e-12);
    let mut w_out = vec![0u8; pad_rows * (pad_k / 2)];
    let mut s_out = vec![0u8; pad_rows * (pad_k.next_multiple_of(512) / 16)];
    pack_bf16_nvfp4(
        &bf16, rows, k, pad_rows, pad_k, gs, &mut w_out, &mut s_out, threads,
    );
    (w_out, s_out, gs)
}

/// Slices row-sharded TP=N weight bytes `[rows, row_bytes]` for `rank`.
pub fn split_tp_rows(raw: &[u8], rows: usize, row_bytes: usize, rank: usize, tp: usize) -> Vec<u8> {
    let local_rows = rows / tp;
    let start = rank * local_rows * row_bytes;
    raw[start..start + local_rows * row_bytes].to_vec()
}

/// Slices col-sharded TP=N weight bytes `[rows, col_bytes]` for `rank`.
pub fn split_tp_cols(raw: &[u8], rows: usize, col_bytes: usize, rank: usize, tp: usize) -> Vec<u8> {
    let local_cols = col_bytes / tp;
    let mut out = vec![0u8; rows * local_cols];
    for r in 0..rows {
        let src0 = r * col_bytes + rank * local_cols;
        out[r * local_cols..(r + 1) * local_cols].copy_from_slice(&raw[src0..src0 + local_cols]);
    }
    out
}

/// Splits routed expert NVFP4 slabs across TP=N in parallel.
pub fn pack_experts_tp(
    w_raw: &[u8],
    s_raw: &[u8],
    rows: usize,
    k: usize,
    tp: usize,
    row_shard: bool,
) -> Vec<(Vec<u8>, Vec<u8>)> {
    let w_row = k / 2;
    let s_row = k / 16;
    let mut out: Vec<(Vec<u8>, Vec<u8>)> = vec![(Vec::new(), Vec::new()); tp];
    std::thread::scope(|sc| {
        for (rank, slot) in out.iter_mut().enumerate() {
            sc.spawn(move || {
                if row_shard {
                    *slot = (
                        split_tp_rows(w_raw, rows, w_row, rank, tp),
                        split_tp_rows(s_raw, rows, s_row, rank, tp),
                    );
                } else {
                    *slot = (
                        split_tp_cols(w_raw, rows, w_row, rank, tp),
                        split_tp_cols(s_raw, rows, s_row, rank, tp),
                    );
                }
            });
        }
    });
    out
}
