//! Local safetensors directory reader with NVFP4 packing.

use serde_json::Value;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tessera_ax8860::qwen4::gguf::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, fp8_to_f32, pack_f32_nvfp4,
};

#[inline]
pub(crate) fn ue8m0_f32(b: u8) -> f32 {
    if b == 0xff {
        0.0
    } else if b == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits(u32::from(b) << 23)
    }
}

#[derive(Clone, Debug)]
pub struct TensorMeta {
    pub shard: PathBuf,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub len: u64,
}

/// Local safetensors directory index with lazy `pread` shard access.
pub struct StDir {
    pub dir: PathBuf,
    pub tensors: HashMap<String, TensorMeta>,
    files: Mutex<HashMap<PathBuf, Arc<File>>>,
}

impl StDir {
    pub fn open(dir: &Path) -> Result<Self, String> {
        let mut shard_files = Vec::new();
        let idx_path = dir.join("model.safetensors.index.json");
        if idx_path.is_file() {
            let text = fs::read_to_string(&idx_path)
                .map_err(|e| format!("read {}: {e}", idx_path.display()))?;
            let root: Value = serde_json::from_str(&text)
                .map_err(|e| format!("parse {}: {e}", idx_path.display()))?;
            let wmap = root["weight_map"]
                .as_object()
                .ok_or("missing weight_map in index json")?;
            let mut seen = HashMap::<String, ()>::new();
            for v in wmap.values() {
                if let Some(rel) = v.as_str()
                    && seen.insert(rel.to_string(), ()).is_none()
                {
                    shard_files.push(dir.join(rel));
                }
            }
            shard_files.sort();
        } else {
            let single = dir.join("model.safetensors");
            if !single.is_file() {
                return Err(format!("no safetensors index or file in {}", dir.display()));
            }
            shard_files.push(single);
        }

        let mut tensors = HashMap::new();
        for path in shard_files {
            parse_header(&path, &mut tensors)?;
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            tensors,
            files: Mutex::new(HashMap::new()),
        })
    }

    pub fn has(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }

    pub fn meta(&self, key: &str) -> Result<&TensorMeta, String> {
        self.tensors
            .get(key)
            .ok_or_else(|| format!("missing tensor `{key}`"))
    }

    fn file_for(&self, path: &Path) -> Result<Arc<File>, String> {
        let mut guard = self.files.lock().map_err(|_| "file cache poisoned")?;
        if let Some(f) = guard.get(path) {
            return Ok(Arc::clone(f));
        }
        let f = Arc::new(File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?);
        guard.insert(path.to_path_buf(), Arc::clone(&f));
        Ok(f)
    }

    pub fn read_at(&self, path: &Path, off: u64, dst: &mut [u8]) -> Result<(), String> {
        let f = self.file_for(path)?;
        pread_all(&f, off, dst)
    }

    pub fn read_raw(&self, key: &str) -> Result<(TensorMeta, Vec<u8>), String> {
        let m = self.meta(key)?.clone();
        let mut buf = vec![0u8; m.len as usize];
        self.read_at(&m.shard, m.offset, &mut buf)?;
        Ok((m, buf))
    }

    pub fn read_f32(&self, key: &str, r0: usize, r1: usize) -> Result<Vec<f32>, String> {
        let m = self.meta(key)?.clone();
        let (rows, cols) = matrix_dims(&m.shape);
        let (lo, hi) = slice_rows(rows, r0, r1)?;
        let elem = dtype_bytes(&m.dtype)?;
        let n_elems = (hi - lo) * cols;
        let mut raw = vec![0u8; n_elems * elem];
        self.read_at(&m.shard, m.offset + (lo * cols * elem) as u64, &mut raw)?;
        let mut out = vec![0.0f32; n_elems];
        decode_f32(&m.dtype, &raw, &mut out)?;
        Ok(out)
    }

    pub fn read_bf16(&self, key: &str, r0: usize, r1: usize) -> Result<Vec<u16>, String> {
        let m = self.meta(key)?.clone();
        let (rows, cols) = matrix_dims(&m.shape);
        let (lo, hi) = slice_rows(rows, r0, r1)?;
        let elem = dtype_bytes(&m.dtype)?;
        let n_elems = (hi - lo) * cols;
        let mut raw = vec![0u8; n_elems * elem];
        self.read_at(&m.shard, m.offset + (lo * cols * elem) as u64, &mut raw)?;
        let mut out = vec![0u16; n_elems];
        if m.dtype == "BF16" {
            for i in 0..n_elems {
                out[i] = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
            }
        } else {
            let mut tmp = vec![0.0f32; n_elems];
            decode_f32(&m.dtype, &raw, &mut tmp)?;
            for i in 0..n_elems {
                out[i] = f32_to_bf16(tmp[i]);
            }
        }
        Ok(out)
    }

    /// Loads linear weights into padded AX8860P NVFP4 slabs.
    #[allow(clippy::too_many_arguments)]
    pub fn load_nvfp4(
        &self,
        stem: &str,
        r0: usize,
        r1: usize,
        c0: usize,
        c1: usize,
        pad_rows: usize,
        pad_k: usize,
        w_out: &mut [u8],
        s_out: &mut [u8],
    ) -> Result<f32, String> {
        let w_key = format!("{stem}.weight");
        let wm = self.meta(&w_key)?.clone();
        if wm.shape.len() != 2 {
            return Err(format!("{w_key}: expected 2D shape, got {:?}", wm.shape));
        }
        let w_stride = pad_k / 2;
        let s_stride = pad_k.next_multiple_of(512) / 16;
        if w_out.len() < pad_rows * w_stride || s_out.len() < pad_rows * s_stride {
            return Err(format!("{stem}: output slab too small"));
        }

        // Zero-repack ModelOpt NVFP4 path.
        if wm.dtype == "U8" && self.has(&format!("{stem}.weight_scale")) {
            return self.copy_nvfp4(stem, &wm, r0, r1, c0, c1, pad_rows, pad_k, w_out, s_out);
        }

        let (rows, cols) = (wm.shape[0], wm.shape[1]);
        let (r_lo, r_hi) = slice_rows(rows, r0, r1)?;
        let (c_lo, c_hi) = slice_rows(cols, c0, c1)?;
        let (nr, nc) = (r_hi - r_lo, c_hi - c_lo);
        if nr > pad_rows || nc > pad_k {
            return Err(format!(
                "{stem}: slice [{nr},{nc}] exceeds [{pad_rows},{pad_k}]"
            ));
        }

        let mut mat = vec![0.0f32; nr * nc];
        if wm.dtype == "F8_E4M3" {
            self.dequant_fp8(stem, &wm, r_lo, r_hi, c_lo, c_hi, &mut mat)?;
        } else {
            let elem = dtype_bytes(&wm.dtype)?;
            let mut row_raw = vec![0u8; nc * elem];
            for r in 0..nr {
                let off = wm.offset + (((r_lo + r) * cols + c_lo) * elem) as u64;
                self.read_at(&wm.shard, off, &mut row_raw)?;
                decode_f32(&wm.dtype, &row_raw, &mut mat[r * nc..(r + 1) * nc])?;
            }
        }
        let mut amax = 0.0f32;
        for &v in &mat {
            amax = amax.max(v.abs());
        }
        let gs = (amax / (6.0 * 448.0)).max(1e-12);
        pack_f32_nvfp4(&mat, nr, nc, pad_rows, pad_k, gs, w_out, s_out);
        Ok(gs)
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_nvfp4(
        &self,
        stem: &str,
        wm: &TensorMeta,
        r0: usize,
        r1: usize,
        c0: usize,
        c1: usize,
        pad_rows: usize,
        pad_k: usize,
        w_out: &mut [u8],
        s_out: &mut [u8],
    ) -> Result<f32, String> {
        let rows = wm.shape[0];
        let cols = wm.shape[1] * 2;
        let (r_lo, r_hi) = slice_rows(rows, r0, r1)?;
        let (c_lo, c_hi) = slice_rows(cols, c0, c1)?;
        if !c_lo.is_multiple_of(16) || !c_hi.is_multiple_of(16) {
            return Err(format!("{stem}: NVFP4 col slice must be multiple of 16"));
        }
        let (nr, nc) = (r_hi - r_lo, c_hi - c_lo);
        if nr > pad_rows || nc > pad_k {
            return Err(format!(
                "{stem}: NVFP4 slice [{nr},{nc}] > [{pad_rows},{pad_k}]"
            ));
        }
        let sm = self.meta(&format!("{stem}.weight_scale"))?.clone();
        let w_src_stride = wm.shape[1];
        let s_src_stride = sm.shape[1];
        let w_dst_stride = pad_k / 2;
        let s_dst_stride = pad_k.next_multiple_of(512) / 16;
        let w_copy = nc / 2;
        let s_copy = nc / 16;

        if c_lo == 0 && w_copy == w_src_stride && w_copy == w_dst_stride {
            let off = wm.offset + (r_lo * w_src_stride) as u64;
            self.read_at(&wm.shard, off, &mut w_out[..nr * w_dst_stride])?;
        } else {
            for r in 0..nr {
                let off = wm.offset + ((r_lo + r) * w_src_stride + c_lo / 2) as u64;
                let dst = &mut w_out[r * w_dst_stride..(r + 1) * w_dst_stride];
                self.read_at(&wm.shard, off, &mut dst[..w_copy])?;
                dst[w_copy..].fill(0);
            }
        }
        if pad_rows > nr {
            w_out[nr * w_dst_stride..pad_rows * w_dst_stride].fill(0);
        }

        if c_lo == 0 && s_copy == s_src_stride && s_copy == s_dst_stride {
            let off = sm.offset + (r_lo * s_src_stride) as u64;
            self.read_at(&sm.shard, off, &mut s_out[..nr * s_dst_stride])?;
        } else {
            for r in 0..nr {
                let off = sm.offset + ((r_lo + r) * s_src_stride + c_lo / 16) as u64;
                let dst = &mut s_out[r * s_dst_stride..(r + 1) * s_dst_stride];
                self.read_at(&sm.shard, off, &mut dst[..s_copy])?;
                dst[s_copy..].fill(0);
            }
        }
        if pad_rows > nr {
            s_out[nr * s_dst_stride..pad_rows * s_dst_stride].fill(0);
        }

        let gs_key = format!("{stem}.weight_scale_2");
        let gs = if self.has(&gs_key) {
            self.read_f32(&gs_key, 0, 0)?[0]
        } else {
            let inv_key = format!("{stem}.weight_global_scale");
            if self.has(&inv_key) {
                1.0 / self.read_f32(&inv_key, 0, 0)?[0]
            } else {
                1.0
            }
        };
        Ok(gs)
    }

    #[allow(clippy::too_many_arguments)]
    fn dequant_fp8(
        &self,
        stem: &str,
        wm: &TensorMeta,
        r_lo: usize,
        r_hi: usize,
        c_lo: usize,
        c_hi: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        let (rows, cols) = (wm.shape[0], wm.shape[1]);
        let (nr, nc) = (r_hi - r_lo, c_hi - c_lo);
        let s_key =
            find_scale(self, stem).ok_or_else(|| format!("{stem}: missing FP8 scale tensor"))?;
        let (sm, s_raw) = self.read_raw(&s_key)?;
        let (sn, sk) = match sm.shape.as_slice() {
            [a, b] => (*a, *b),
            [a] => (*a, 1),
            [] => (1, 1),
            other => return Err(format!("{s_key}: bad scale shape {other:?}")),
        };
        let bn = rows.div_ceil(sn).max(1);
        let bk = cols.div_ceil(sk).max(1);
        let mut s_f32 = vec![0.0f32; sn * sk];
        if sm.dtype == "F8_E8M0" || sm.dtype == "U8" {
            for i in 0..s_f32.len() {
                s_f32[i] = ue8m0_f32(s_raw[i]);
            }
        } else {
            decode_f32(&sm.dtype, &s_raw, &mut s_f32)?;
        }
        let mut row_b = vec![0u8; nc];
        for r in 0..nr {
            let gr = r_lo + r;
            let off = wm.offset + (gr * cols + c_lo) as u64;
            self.read_at(&wm.shard, off, &mut row_b)?;
            let sr = gr / bn;
            let dst = &mut out[r * nc..(r + 1) * nc];
            for c in 0..nc {
                let sc = s_f32[sr * sk + (c_lo + c) / bk];
                dst[c] = fp8_to_f32(row_b[c]) * sc;
            }
        }
        Ok(())
    }
}

fn find_scale(st: &StDir, stem: &str) -> Option<String> {
    const SUFFIXES: &[&str] = &[".scale", ".weight_scale", ".weight_scale_inv"];
    for sfx in SUFFIXES {
        let k = format!("{stem}{sfx}");
        if st.has(&k) {
            return Some(k);
        }
    }
    None
}

fn parse_header(path: &Path, out: &mut HashMap<String, TensorMeta>) -> Result<(), String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut len_b = [0u8; 8];
    f.read_exact(&mut len_b)
        .map_err(|e| format!("header len {}: {e}", path.display()))?;
    let hdr_len = u64::from_le_bytes(len_b);
    let mut hdr = vec![0u8; hdr_len as usize];
    f.read_exact(&mut hdr)
        .map_err(|e| format!("header body {}: {e}", path.display()))?;
    let map: HashMap<String, Value> =
        serde_json::from_slice(&hdr).map_err(|e| format!("header json {}: {e}", path.display()))?;
    let base = 8 + hdr_len;
    for (name, val) in map {
        if name == "__metadata__" {
            continue;
        }
        let dtype = val["dtype"]
            .as_str()
            .ok_or_else(|| format!("{name}: missing dtype"))?
            .to_string();
        let shape_arr = val["shape"]
            .as_array()
            .ok_or_else(|| format!("{name}: missing shape"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            shape.push(d.as_u64().ok_or_else(|| format!("{name}: bad dim"))? as usize);
        }
        let offs = val["data_offsets"]
            .as_array()
            .ok_or_else(|| format!("{name}: missing data_offsets"))?;
        let a = offs[0].as_u64().ok_or("bad offset[0]")?;
        let b = offs[1].as_u64().ok_or("bad offset[1]")?;
        out.insert(
            name,
            TensorMeta {
                shard: path.to_path_buf(),
                dtype,
                shape,
                offset: base + a,
                len: b - a,
            },
        );
    }
    Ok(())
}

fn matrix_dims(shape: &[usize]) -> (usize, usize) {
    match shape {
        [] => (1, 1),
        [a] => (*a, 1),
        [a, rest @ ..] => (*a, rest.iter().product()),
    }
}

fn slice_rows(total: usize, r0: usize, r1: usize) -> Result<(usize, usize), String> {
    let hi = if r1 == 0 { total } else { r1 };
    if r0 > hi || hi > total {
        return Err(format!("slice {r0}..{hi} out of 0..{total}"));
    }
    Ok((r0, hi))
}

fn dtype_bytes(dtype: &str) -> Result<usize, String> {
    match dtype {
        "F32" => Ok(4),
        "BF16" | "F16" => Ok(2),
        "F8_E4M3" | "F8_E8M0" | "U8" => Ok(1),
        other => Err(format!("unsupported dtype `{other}`")),
    }
}

fn decode_f32(dtype: &str, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    match dtype {
        "F32" => {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = f32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap());
            }
        }
        "BF16" => {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = bf16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
            }
        }
        "F16" => {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
            }
        }
        other => return Err(format!("cannot decode `{other}` as f32")),
    }
    Ok(())
}

fn pread_all(f: &File, mut off: u64, mut dst: &mut [u8]) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        while !dst.is_empty() {
            let n = f.read_at(dst, off).map_err(|e| format!("pread: {e}"))?;
            if n == 0 {
                return Err("unexpected EOF during pread".into());
            }
            off += n as u64;
            dst = &mut dst[n..];
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = (f, off, dst);
        Err("pread requires unix".into())
    }
}
