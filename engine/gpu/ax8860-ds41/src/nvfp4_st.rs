//! Safetensors NVFP4/MXFP8/BF16 loader, host Engram reader, and TCP streamer.

use serde_json::Value;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use tessera_ax8860::qwen4::gguf::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, fp8_to_f32, pack_f32_mxfp8, pack_f32_nvfp4,
};

const FP4_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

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
pub(crate) struct TensorMeta {
    pub shard: PathBuf,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub len: u64,
}

struct EngramRam {
    weight: Option<Vec<u8>>,
    scale: Vec<u8>,
    w_cols: usize,
    s_cols: usize,
    n_rows: usize,
    is_mxfp4: bool,
}

/// Local safetensors directory index with lazy `pread` shard access.
pub(crate) struct StDir {
    pub tensors: HashMap<String, TensorMeta>,
    files: Mutex<HashMap<PathBuf, Arc<File>>>,
    ram_engram: HashMap<usize, OnceLock<EngramRam>>,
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
        let mut ram_engram = HashMap::new();
        for k in tensors.keys() {
            if let Some(rest) = k.strip_prefix("layers.")
                && let Some(id_s) = rest.strip_suffix(".engram.embed.weight")
                && let Ok(lid) = id_s.parse::<usize>()
            {
                ram_engram.insert(lid, OnceLock::new());
            }
        }
        Ok(Self {
            tensors,
            files: Mutex::new(HashMap::new()),
            ram_engram,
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
        if (wm.dtype == "U8" || wm.dtype == "I8") && self.has(&format!("{stem}.weight_scale")) {
            return self.copy_nvfp4(stem, &wm, r0, r1, c0, c1, pad_rows, pad_k, w_out, s_out);
        }

        // Packed MXFP4 path: dequantize and repack to NVFP4.
        if (wm.dtype == "U8" || wm.dtype == "I8") && self.has(&format!("{stem}.scale")) {
            let (rows, cols) = (wm.shape[0], wm.shape[1] * 2);
            let (r_lo, r_hi) = slice_rows(rows, r0, r1)?;
            let (c_lo, c_hi) = slice_rows(cols, c0, c1)?;
            let (nr, nc) = (r_hi - r_lo, c_hi - c_lo);
            let (sm, s_raw) = self.read_raw(&format!("{stem}.scale"))?;
            let sk = sm.shape.get(1).copied().unwrap_or(1);
            let bk = cols.div_ceil(sk).max(1);
            let (mut mat, mut row_raw) = (vec![0.0f32; nr * nc], vec![0u8; nc / 2]);
            for r in 0..nr {
                let off = wm.offset + ((r_lo + r) * wm.shape[1] + c_lo / 2) as u64;
                self.read_at(&wm.shard, off, &mut row_raw)?;
                for c in 0..nc {
                    let b = row_raw[c / 2];
                    let nib = if c % 2 == 0 { b & 0xf } else { b >> 4 } as usize;
                    let sc = ue8m0_f32(s_raw[(r_lo + r) * sk + (c_lo + c) / bk]);
                    mat[r * nc + c] = FP4_LUT[nib] * sc;
                }
            }
            let gs = (mat.iter().fold(0.0f32, |m, &v| m.max(v.abs())) / (6.0 * 448.0)).max(1e-12);
            pack_f32_nvfp4(&mat, nr, nc, pad_rows, pad_k, gs, w_out, s_out);
            return Ok(gs);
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

    /// Loads linear weights into AX8860P OCP MXFP8 slabs.
    #[allow(clippy::too_many_arguments)]
    pub fn load_mxfp8(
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
    ) -> Result<(), String> {
        let w_key = format!("{stem}.weight");
        let wm = self.meta(&w_key)?.clone();
        if wm.shape.len() != 2 {
            return Err(format!("{w_key}: expected 2D shape, got {:?}", wm.shape));
        }
        let k_groups = pad_k / 16;
        if w_out.len() < pad_rows * pad_k || s_out.len() < pad_rows * k_groups {
            return Err(format!("{stem}: MXFP8 output slab too small"));
        }
        let (rows, cols) = (wm.shape[0], wm.shape[1]);
        let (r_lo, r_hi) = slice_rows(rows, r0, r1)?;
        let (c_lo, c_hi) = slice_rows(cols, c0, c1)?;
        let (nr, nc) = (r_hi - r_lo, c_hi - c_lo);
        if nr > pad_rows || nc > pad_k {
            return Err(format!(
                "{stem}: MXFP8 slice [{nr},{nc}] exceeds [{pad_rows},{pad_k}]"
            ));
        }
        if wm.dtype == "F8_E4M3"
            && let Some(s_key) = find_scale(self, stem)
        {
            let (sm, s_raw) = self.read_raw(&s_key)?;
            if (sm.dtype == "F8_E8M0" || sm.dtype == "U8") && c_lo.is_multiple_of(16) {
                let (sn, sk) = match sm.shape.as_slice() {
                    [a, b] => (*a, *b),
                    [a] => (*a, 1),
                    [] => (1, 1),
                    other => return Err(format!("{s_key}: bad scale shape {other:?}")),
                };
                let bn = rows.div_ceil(sn).max(1);
                let bk = cols.div_ceil(sk).max(1);
                if bk.is_multiple_of(16) {
                    w_out[..pad_rows * pad_k].fill(0);
                    s_out[..pad_rows * k_groups].fill(0x7f);
                    if c_lo == 0 && nc == cols && nc == pad_k {
                        let off = wm.offset + (r_lo * cols) as u64;
                        self.read_at(&wm.shard, off, &mut w_out[..nr * pad_k])?;
                    } else {
                        for r in 0..nr {
                            let off = wm.offset + ((r_lo + r) * cols + c_lo) as u64;
                            self.read_at(&wm.shard, off, &mut w_out[r * pad_k..r * pad_k + nc])?;
                        }
                    }
                    let nc_grp = nc.div_ceil(16);
                    for r in 0..nr {
                        let sr = (r_lo + r) / bn;
                        let tile = r / 128;
                        let o = r % 128;
                        let base = tile * k_groups;
                        for kb in 0..nc_grp {
                            let sb = s_raw[sr * sk + (c_lo + kb * 16) / bk];
                            s_out[(base + kb) * 128 + o] = if sb == 0xff { 0x7f } else { sb };
                        }
                    }
                    return Ok(());
                }
            }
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
        pack_f32_mxfp8(&mat, nr, nc, pad_rows, pad_k, w_out, s_out);
        Ok(())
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

    /// True if `layer_id` has full Engram weights in RAM.
    pub fn engram_layer_full(&self, layer_id: usize) -> bool {
        self.ram_engram
            .get(&layer_id)
            .and_then(OnceLock::get)
            .is_some_and(|r| r.weight.is_some())
    }

    /// Preloads Engram tables (full or scale-only) within available RAM.
    pub fn start_engram_preload(st: &Arc<Self>, layer_ids: &[usize]) {
        let mut cands = Vec::new();
        for &lid in layer_ids {
            let wk = format!("layers.{lid}.engram.embed.weight");
            let sk = format!("layers.{lid}.engram.embed.scale");
            if let (Ok(wm), Ok(sm)) = (st.meta(&wk), st.meta(&sk))
                && st.ram_engram.contains_key(&lid)
            {
                cands.push((lid, wm.clone(), sm.clone()));
            }
        }
        if cands.is_empty() {
            return;
        }
        let avail = host_mem_available_bytes();
        let mut budget = avail.saturating_sub(6u64 << 30);
        let mut plans = Vec::new();
        let mut planned_bytes = 0u64;
        for (lid, wm, sm) in cands {
            let full = wm.len.saturating_add(sm.len);
            if full <= budget {
                budget -= full;
                planned_bytes = planned_bytes.saturating_add(full);
                plans.push((lid, wm, sm, true));
            } else if sm.len <= budget {
                budget -= sm.len;
                planned_bytes = planned_bytes.saturating_add(sm.len);
                plans.push((lid, wm, sm, false));
            }
        }
        if plans.is_empty() {
            eprintln!(
                "[engram-ram] skipping preload ({:.2} GiB avail)",
                avail as f64 / 1073741824.0,
            );
            return;
        }
        eprintln!(
            "[engram-ram] background preload starting: {} layers ({:.2} GiB of {:.2} GiB avail)",
            plans.len(),
            planned_bytes as f64 / 1073741824.0,
            avail as f64 / 1073741824.0,
        );
        for (lid, wm, sm, load_weight) in plans {
            let weak: Weak<StDir> = Arc::downgrade(st);
            let _ = std::thread::Builder::new()
                .name(format!("engram-ram-l{lid}"))
                .spawn(move || preload_engram_layer(weak, lid, wm, sm, load_weight));
        }
    }

    /// Reads and dequantizes host Engram rows to BF16.
    pub fn read_engram(&self, layer_id: usize, ids: &[u64]) -> Result<Vec<u16>, String> {
        if let Some(ram) = self.ram_engram.get(&layer_id).and_then(OnceLock::get) {
            let hd = if ram.is_mxfp4 {
                ram.w_cols * 2
            } else {
                ram.w_cols
            };
            let gs = hd / ram.s_cols;
            let mut out = vec![0u16; ids.len() * hd];
            if let Some(ref weight) = ram.weight {
                for (idx, &row) in ids.iter().enumerate() {
                    let r = row as usize;
                    if r >= ram.n_rows {
                        return Err(format!("engram L{layer_id} row {row} >= {}", ram.n_rows));
                    }
                    let w_row = &weight[r * ram.w_cols..(r + 1) * ram.w_cols];
                    let s_row = &ram.scale[r * ram.s_cols..(r + 1) * ram.s_cols];
                    dequant_engram_row(
                        w_row,
                        s_row,
                        ram.is_mxfp4,
                        gs,
                        &mut out[idx * hd..(idx + 1) * hd],
                    );
                }
            } else {
                let wm = self.meta(&format!("layers.{layer_id}.engram.embed.weight"))?;
                let wf = self.file_for(&wm.shard)?;
                let mut w_row = vec![0u8; ram.w_cols];
                for (idx, &row) in ids.iter().enumerate() {
                    let r = row as usize;
                    if r >= ram.n_rows {
                        return Err(format!("engram L{layer_id} row {row} >= {}", ram.n_rows));
                    }
                    pread_all(&wf, wm.offset + (r * ram.w_cols) as u64, &mut w_row)?;
                    let s_row = &ram.scale[r * ram.s_cols..(r + 1) * ram.s_cols];
                    dequant_engram_row(
                        &w_row,
                        s_row,
                        ram.is_mxfp4,
                        gs,
                        &mut out[idx * hd..(idx + 1) * hd],
                    );
                }
            }
            return Ok(out);
        }
        let wm = self.meta(&format!("layers.{layer_id}.engram.embed.weight"))?;
        let sm = self.meta(&format!("layers.{layer_id}.engram.embed.scale"))?;
        let (w_cols, s_cols) = (wm.shape[1], sm.shape[1]);
        let is_mxfp4 = wm.dtype == "U8";
        let hd = if is_mxfp4 { w_cols * 2 } else { w_cols };
        let gs = hd / s_cols;
        let (wf, sf) = (self.file_for(&wm.shard)?, self.file_for(&sm.shard)?);
        for &row in ids {
            if (row as usize) >= wm.shape[0] {
                return Err(format!("engram L{layer_id} row {row} >= {}", wm.shape[0]));
            }
        }
        let mut out = vec![0u16; ids.len() * hd];
        let (mut w_row, mut s_row) = (vec![0u8; w_cols], vec![0u8; s_cols]);
        for (idx, &row) in ids.iter().enumerate() {
            let r = row as usize;
            pread_all(&wf, wm.offset + (r * w_cols) as u64, &mut w_row)?;
            pread_all(&sf, sm.offset + (r * s_cols) as u64, &mut s_row)?;
            dequant_engram_row(
                &w_row,
                &s_row,
                is_mxfp4,
                gs,
                &mut out[idx * hd..(idx + 1) * hd],
            );
        }
        Ok(out)
    }
}

fn dequant_engram_row(w_row: &[u8], s_row: &[u8], is_mxfp4: bool, gs: usize, dst: &mut [u16]) {
    if is_mxfp4 {
        let bpg = gs / 2;
        for (g, &sb) in s_row.iter().enumerate() {
            let sv = ue8m0_f32(sb);
            for j in 0..bpg {
                let byte = w_row[g * bpg + j];
                dst[g * gs + 2 * j] = f32_to_bf16(FP4_LUT[(byte & 0x0f) as usize] * sv);
                dst[g * gs + 2 * j + 1] = f32_to_bf16(FP4_LUT[(byte >> 4) as usize] * sv);
            }
        }
    } else {
        for (g, &sb) in s_row.iter().enumerate() {
            let sv = ue8m0_f32(sb);
            for j in 0..gs {
                dst[g * gs + j] = f32_to_bf16(fp8_to_f32(w_row[g * gs + j]) * sv);
            }
        }
    }
}

fn host_mem_available_bytes() -> u64 {
    let Ok(txt) = fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            return kb.saturating_mul(1024);
        }
    }
    0
}

fn preload_chunked(weak: &Weak<StDir>, f: &File, base: u64, len: usize) -> Option<Vec<u8>> {
    let mut buf = vec![0u8; len];
    let step = 16 * 1024 * 1024;
    let mut pos = 0usize;
    while pos < len {
        if weak.strong_count() == 0 {
            return None;
        }
        let end = (pos + step).min(len);
        if pread_all(f, base + pos as u64, &mut buf[pos..end]).is_err() {
            return None;
        }
        pos = end;
    }
    Some(buf)
}

fn preload_engram_layer(
    weak: Weak<StDir>,
    lid: usize,
    wm: TensorMeta,
    sm: TensorMeta,
    load_weight: bool,
) {
    let t0 = std::time::Instant::now();
    let (wf, sf) = {
        let Some(st) = weak.upgrade() else {
            return;
        };
        let (Ok(wf), Ok(sf)) = (st.file_for(&wm.shard), st.file_for(&sm.shard)) else {
            return;
        };
        (wf, sf)
    };
    let Some(scale) = preload_chunked(&weak, &sf, sm.offset, sm.len as usize) else {
        return;
    };
    let weight = if load_weight {
        match preload_chunked(&weak, &wf, wm.offset, wm.len as usize) {
            Some(w) => Some(w),
            None => return,
        }
    } else {
        None
    };
    let Some(st) = weak.upgrade() else {
        return;
    };
    if let Some(cell) = st.ram_engram.get(&lid) {
        let bytes = sm.len + if load_weight { wm.len } else { 0 };
        let _ = cell.set(EngramRam {
            weight,
            scale,
            w_cols: wm.shape[1],
            s_cols: sm.shape[1],
            n_rows: wm.shape[0],
            is_mxfp4: wm.dtype == "U8",
        });
        let kind = if load_weight { "full" } else { "scale-only" };
        eprintln!(
            "[engram-ram] L{lid} {kind} ready ({:.2} GiB) in {:.2}s",
            bytes as f64 / 1073741824.0,
            t0.elapsed().as_secs_f64()
        );
    }
}

/// Packs layer projections into one contiguous host staging slab.
type ProjOffs = (usize, usize, usize);

pub(crate) struct SlabPacker {
    buf: Vec<u8>,
}

impl SlabPacker {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    fn alloc(&mut self, len: usize) -> usize {
        let off = self.buf.len().next_multiple_of(64);
        self.buf.resize(off + len, 0);
        off
    }

    #[allow(clippy::too_many_arguments)]
    fn add_proj_gs(
        &mut self,
        st: &StDir,
        stem: &str,
        r0: usize,
        r1: usize,
        c0: usize,
        c1: usize,
        pad_rows: usize,
        pad_k: usize,
    ) -> Result<(ProjOffs, f32), String> {
        let w_bytes = pad_rows * (pad_k / 2);
        let s_bytes = pad_rows * (pad_k.next_multiple_of(512) / 16);
        let f_bytes = pad_rows * 2;
        let w_off = self.alloc(w_bytes);
        let s_off = self.alloc(s_bytes);
        let f_off = self.alloc(f_bytes);
        let mut w_tmp = vec![0u8; w_bytes];
        let mut s_tmp = vec![0u8; s_bytes];
        let gs = st.load_nvfp4(
            stem, r0, r1, c0, c1, pad_rows, pad_k, &mut w_tmp, &mut s_tmp,
        )?;
        self.buf[w_off..w_off + w_bytes].copy_from_slice(&w_tmp);
        self.buf[s_off..s_off + s_bytes].copy_from_slice(&s_tmp);
        let fb = f32_to_bf16(gs).to_le_bytes();
        for r in 0..pad_rows {
            self.buf[f_off + 2 * r] = fb[0];
            self.buf[f_off + 2 * r + 1] = fb[1];
        }
        Ok(((w_off, s_off, f_off), gs))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_mxfp8(
        &mut self,
        st: &StDir,
        stem: &str,
        r0: usize,
        r1: usize,
        c0: usize,
        c1: usize,
        pad_rows: usize,
        pad_k: usize,
    ) -> Result<(usize, usize), String> {
        let w_bytes = pad_rows * pad_k;
        let s_bytes = pad_rows * (pad_k / 16);
        let w_off = self.alloc(w_bytes);
        let s_off = self.alloc(s_bytes);
        let mut w_tmp = vec![0u8; w_bytes];
        let mut s_tmp = vec![0u8; s_bytes];
        st.load_mxfp8(
            stem, r0, r1, c0, c1, pad_rows, pad_k, &mut w_tmp, &mut s_tmp,
        )?;
        self.buf[w_off..w_off + w_bytes].copy_from_slice(&w_tmp);
        self.buf[s_off..s_off + s_bytes].copy_from_slice(&s_tmp);
        Ok((w_off, s_off))
    }

    pub(crate) fn add_hc_bf16(&mut self, st: &StDir, key: &str) -> Result<(usize, usize), String> {
        let mat = st.read_f32(key, 0, 0)?;
        let w_off = self.alloc(mat.len() * 2);
        for (i, &v) in mat.iter().enumerate() {
            let b = f32_to_bf16(v).to_le_bytes();
            self.buf[w_off + 2 * i] = b[0];
            self.buf[w_off + 2 * i + 1] = b[1];
        }
        Ok((w_off, 0))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_proj(
        &mut self,
        st: &StDir,
        stem: &str,
        r0: usize,
        r1: usize,
        c0: usize,
        c1: usize,
        pad_rows: usize,
        pad_k: usize,
    ) -> Result<(usize, usize, usize), String> {
        Ok(self
            .add_proj_gs(st, stem, r0, r1, c0, c1, pad_rows, pad_k)?
            .0)
    }

    pub(crate) fn upload(
        self,
        ctx: &crate::axcl_rt::AxclDeviceCtx,
    ) -> Result<crate::axcl_rt::AxclDevBuf, String> {
        let dev = ctx.alloc_with_pa(self.buf.len(), false)?;
        ctx.h2d(&dev, &self.buf)?;
        Ok(dev)
    }
}

pub(crate) fn rel_proj(base: u64, offs: (usize, usize, usize)) -> super::turbo_proto::PhyProj {
    super::turbo_proto::PhyProj {
        w: base + offs.0 as u64,
        s: base + offs.1 as u64,
        f: base + offs.2 as u64,
    }
}

pub(crate) fn rel_mxfp8(base: u64, offs: (usize, usize)) -> super::turbo_proto::PhyProj {
    super::turbo_proto::PhyProj {
        w: base + offs.0 as u64,
        s: base + offs.1 as u64,
        f: 0,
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
        "F8_E4M3" | "F8_E8M0" | "U8" | "I8" => Ok(1),
        other => Err(format!("unsupported dtype `{other}`")),
    }
}

fn decode_f32(dtype: &str, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = match dtype {
            "F32" => f32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap()),
            "BF16" => bf16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])),
            "F16" => f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])),
            other => return Err(format!("cannot decode `{other}` as f32")),
        };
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
