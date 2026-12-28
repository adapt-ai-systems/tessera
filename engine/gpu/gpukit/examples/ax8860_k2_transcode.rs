//! Decodes a real Inkling-2 EXLR8 K2 expert and measures AX8860P LUT SQNR.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
const NF4_LEVELS: [f32; 16] = [
    -1.0,
    -0.6961928,
    -0.52507305,
    -0.3949175,
    -0.28444138,
    -0.18477343,
    -0.09105004,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.33791524,
    0.44070983,
    0.562617,
    0.72295684,
    1.0,
];

#[cfg(all(feature = "ax8860", target_os = "linux"))]
const LM16_LEVELS: [f32; 16] = [
    -1.0000, -0.7523, -0.5944, -0.4682, -0.3596, -0.2610, -0.1684, -0.0802, 0.0802, 0.1684, 0.2610,
    0.3596, 0.4682, 0.5944, 0.7523, 1.0000,
];

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn read_tensor_bytes(
    path: &std::path::Path,
    name: &str,
    max_bytes: usize,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};

    let mut file = File::open(path)?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    let mut hdr_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut hdr_bytes)?;
    let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes)?;
    let entry = hdr
        .get(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    let offsets = entry
        .get("data_offsets")
        .and_then(|v| v.as_array())
        .ok_or("missing data_offsets")?;
    let start = offsets[0].as_u64().ok_or("bad start")?;
    let end = offsets[1].as_u64().ok_or("bad end")?;
    let take = ((end - start) as usize).min(max_bytes);
    let mut out = vec![0u8; take];
    file.seek(SeekFrom::Start(8 + header_len + start))?;
    file.read_exact(&mut out)?;
    Ok(out)
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * 2.0f32.powi(-24);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    let fexp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | fexp | (mant << 13))
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn sqnr_lut4(weights: &[f32], levels: &[f32; 16], group_size: usize) -> f32 {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    let mut g = 0usize;
    while g < weights.len() {
        let end = (g + group_size).min(weights.len());
        let mut amax = 0.0f32;
        for &w in &weights[g..end] {
            amax = amax.max(w.abs());
        }
        let inv = if amax > 0.0 { 1.0 / amax } else { 0.0 };
        for &w in &weights[g..end] {
            let scaled = w * inv;
            let mut best = levels[0];
            let mut best_d = (scaled - best).abs();
            for &lv in &levels[1..] {
                let d = (scaled - lv).abs();
                if d < best_d {
                    best_d = d;
                    best = lv;
                }
            }
            let wf = f64::from(w);
            let df = wf - f64::from(best * amax);
            sig += wf * wf;
            err += df * df;
        }
        g = end;
    }
    if err == 0.0 {
        f32::INFINITY
    } else {
        (10.0 * (sig / err).log10()) as f32
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::env;
    use std::path::Path;
    use tessera_mem::trellis::{self, Codebook};

    let args: Vec<String> = env::args().collect();
    let Some(model_dir) = args.get(1) else {
        return Err("usage: ax8860_k2_transcode <model_dir> [layer] [rows]".into());
    };
    let layer: usize = args.get(2).map_or(Ok(0), |s| s.parse())?;
    let rows: usize = args.get(3).map_or(Ok(256), |s| s.parse())?;
    let root = Path::new(model_dir);

    let width = 2304usize;
    let row_bytes = width * 2 / 8;
    let k2_path = root.join(format!("experts/exlr8-layer-{layer:03}.k2.safetensors"));
    let idx_path = root.join(format!("experts/exlr8-layer-{layer:03}.index.safetensors"));

    let codes = read_tensor_bytes(&k2_path, "trellis.gate.pmcgx", rows * row_bytes)?;
    let su_raw = read_tensor_bytes(&idx_path, "k2.gate.su_block", 18 * 2)?;
    let sv_raw = read_tensor_bytes(&idx_path, "k2.gate.svh", rows * 2)?;

    let mut suh = vec![0.0f32; width];
    for blk in 0..18usize {
        let scale = f16_to_f32(u16::from_le_bytes([su_raw[2 * blk], su_raw[2 * blk + 1]]));
        for c in 0..128usize {
            suh[blk * 128 + c] = scale;
        }
    }

    let mut decoded = vec![0.0f32; rows * width];
    for r in 0..rows {
        let svh = f16_to_f32(u16::from_le_bytes([sv_raw[2 * r], sv_raw[2 * r + 1]]));
        let row_codes = &codes[r * row_bytes..(r + 1) * row_bytes];
        let dst = &mut decoded[r * width..(r + 1) * width];
        trellis::decode_row(2, Codebook::Pmcgx, row_codes, &suh, svh, dst)
            .ok_or("trellis::decode_row failed")?;
    }

    let nf4_sqnr = sqnr_lut4(&decoded, &NF4_LEVELS, 128);
    let lm16_sqnr = sqnr_lut4(&decoded, &LM16_LEVELS, 128);
    let mut amax = 0.0f32;
    for &w in &decoded {
        amax = amax.max(w.abs());
    }
    println!(
        "K2 TRANSCODE layer={layer:03} expert=0 proj=gate rows={rows} width={width} elems={} amax={amax:.5} | NF4_FP8_LUT SQNR={nf4_sqnr:.2} dB | LM16_FP8_LUT SQNR={lm16_sqnr:.2} dB",
        decoded.len()
    );
    Ok(())
}

#[cfg(not(all(feature = "ax8860", target_os = "linux")))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    Err("rebuild on Linux with --features ax8860".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run()
}
