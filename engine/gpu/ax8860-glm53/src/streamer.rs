//! Zero-disk 8-connection ranged ModelScope / local shard-streaming engine for.

use super::pack::process_shard;
use super::protocol::{CpuTensorKind, SlabKind};
use super::weights::Glm53Config;
use crate::st::ue8m0_f32;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, mpsc};
use std::time::Instant;
use tessera_ax8860::qwen4::gguf::{bf16_to_f32, f16_to_f32, f32_to_bf16, fp8_to_f32};

pub const DEFAULT_MODELSCOPE_REPO: &str = "Inferact/GLM-5.3-NVFP4";
pub const DEFAULT_STAGE_DIR: &str = "/dev/shm/glm53_stage";
pub const DEFAULT_HTTP_CONNS: usize = 8;
pub const DEFAULT_PREFETCH: usize = 2;
const RANGED_MIN_BYTES: u64 = 16 * 1024 * 1024;

/// Target consumer for streamed GLM-5.3 TP=4 weights (TCP push.
pub trait ShardSink {
    fn on_config(&mut self, cfg_json: &str, cfg: &Glm53Config) -> Result<(), String>;
    fn on_tokenizer(&mut self, _tok_json: &str) -> Result<(), String> {
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn on_nvfp4_slab(
        &mut self,
        rank: usize,
        kind: SlabKind,
        layer: usize,
        sub_idx: usize,
        gs: f32,
        w: &[u8],
        s: &[u8],
    ) -> Result<(), String>;
    fn on_cpu_f32(
        &mut self,
        rank: usize,
        kind: CpuTensorKind,
        layer: usize,
        vals: &[f32],
    ) -> Result<(), String>;
    fn on_cpu_bf16(
        &mut self,
        rank: usize,
        kind: CpuTensorKind,
        layer: usize,
        vals: &[u16],
    ) -> Result<(), String>;
    fn on_embed_tokens(&mut self, embed_bf16: Vec<u16>) -> Result<(), String>;
    fn finish_weights(&mut self) -> Result<(), String>;
}

/// Source specification for shard streaming.
#[derive(Clone, Debug)]
pub enum StreamSource {
    LocalDir(PathBuf),
    Remote {
        base_url: String,
        stage_dir: PathBuf,
        conns: usize,
        prefetch: usize,
    },
}

impl StreamSource {
    pub fn modelscope(repo: &str, stage_dir: PathBuf, conns: usize, prefetch: usize) -> Self {
        Self::Remote {
            base_url: format!("https://modelscope.cn/models/{repo}/resolve/master"),
            stage_dir,
            conns: conns.max(1),
            prefetch: prefetch.max(1),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct ShardEntry {
    pub(super) dtype: String,
    pub(super) shape: Vec<usize>,
    offset: u64,
    len: u64,
}

pub(super) struct SingleShard {
    file: File,
    pub(super) entries: HashMap<String, ShardEntry>,
}

impl SingleShard {
    fn open(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut lb = [0u8; 8];
        f.read_exact(&mut lb)
            .map_err(|e| format!("header len {}: {e}", path.display()))?;
        let hdr_len = u64::from_le_bytes(lb);
        let mut hdr = vec![0u8; hdr_len as usize];
        f.read_exact(&mut hdr)
            .map_err(|e| format!("header body {}: {e}", path.display()))?;
        let map: HashMap<String, Value> = serde_json::from_slice(&hdr)
            .map_err(|e| format!("header json {}: {e}", path.display()))?;
        let base = 8 + hdr_len;
        let mut entries = HashMap::with_capacity(map.len());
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
            entries.insert(
                name,
                ShardEntry {
                    dtype,
                    shape,
                    offset: base + a,
                    len: b - a,
                },
            );
        }
        Ok(Self { file: f, entries })
    }

    fn read_at(&self, off: u64, dst: &mut [u8]) -> Result<(), String> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let mut cur_off = off;
            let mut rem = dst;
            while !rem.is_empty() {
                let n = self
                    .file
                    .read_at(rem, cur_off)
                    .map_err(|e| format!("pread: {e}"))?;
                if n == 0 {
                    return Err("unexpected EOF".into());
                }
                cur_off += n as u64;
                rem = &mut rem[n..];
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = (off, dst);
            Err("pread requires unix".into())
        }
    }

    pub(super) fn read_all(&self, key: &str) -> Result<(ShardEntry, Vec<u8>), String> {
        let e = self
            .entries
            .get(key)
            .ok_or_else(|| format!("missing `{key}` in shard"))?
            .clone();
        let mut buf = vec![0u8; e.len as usize];
        self.read_at(e.offset, &mut buf)?;
        Ok((e, buf))
    }
}

/// Companion tensor cached in host RAM only if split.
pub(super) struct PendingTensor {
    pub(super) dtype: String,
    pub(super) shape: Vec<usize>,
    pub(super) raw: Vec<u8>,
}

/// Parses a GLM-5.3 tensor name into `(stem, suffix)`.
pub(super) fn split_stem(key: &str) -> Option<(&str, &str)> {
    const SUFFIXES: [&str; 7] = [
        ".weight_scale_inv",
        ".weight_scale_2",
        ".weight_global_scale",
        ".weight_scale",
        ".scale_inv",
        ".weight",
        ".bias",
    ];
    for sfx in SUFFIXES {
        if let Some(stem) = key.strip_suffix(sfx) {
            return Some((stem, sfx));
        }
    }
    if key.ends_with(".e_score_correction_bias") {
        return Some((key, ""));
    }
    None
}

/// Returns true if this tensor key is needed for.
pub(crate) fn is_needed_key(key: &str, n_layers: usize) -> bool {
    if key == "model.embed_tokens.weight"
        || key == "model.norm.weight"
        || key.starts_with("lm_head.")
    {
        return !key.ends_with(".input_scale");
    }
    if let Some(rest) = key.strip_prefix("model.layers.") {
        let Some((num_s, tail)) = rest.split_once('.') else {
            return false;
        };
        let Ok(layer) = num_s.parse::<usize>() else {
            return false;
        };
        if layer >= n_layers {
            // Skips unused BF16 MTP layer 78+ (or layers >= --max-layers).
            return false;
        }
        return !tail.ends_with(".input_scale");
    }
    false
}

/// Probes total byte size via `GET -r 0-0` (works.
fn probe_content_length(url: &str) -> Option<u64> {
    let out = Command::new("curl")
        .args([
            "-fsSL",
            "--retry",
            "3",
            "--retry-delay",
            "1",
            "-r",
            "0-0",
            "-D",
            "-",
            "-o",
            "/dev/null",
            url,
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut range_total = None;
    let mut content_len = None;
    for line in text.lines() {
        let lower = line.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("content-range:")
            && let Some((_, tot)) = rest.rsplit_once('/')
            && let Ok(v) = tot.trim().parse::<u64>()
            && v > 0
        {
            range_total = Some(v);
        }
        if let Some(rest) = lower.strip_prefix("content-length:")
            && let Ok(v) = rest.trim().parse::<u64>()
            && v > 0
        {
            content_len = Some(v);
        }
    }
    range_total.or(content_len)
}

/// Downloads `url` into `dst` atomically using single-stream `curl` (fallback `wget`).
pub(crate) fn download_file(url: &str, dst: &Path) -> Result<(), String> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let tmp = dst.with_extension("part");
    let status = Command::new("curl")
        .args([
            "-fsSL",
            "--retry",
            "5",
            "--retry-delay",
            "2",
            "-C",
            "-",
            "-o",
        ])
        .arg(&tmp)
        .arg(url)
        .status();
    let ok = match status {
        Ok(st) if st.success() => true,
        _ => {
            let st2 = Command::new("wget")
                .args(["-q", "-c", "-O"])
                .arg(&tmp)
                .arg(url)
                .status()
                .map_err(|e| format!("download `{url}` failed (neither curl nor wget): {e}"))?;
            st2.success()
        }
    };
    if !ok {
        return Err(format!("download failed for {url}"));
    }
    fs::rename(&tmp, dst).map_err(|e| format!("rename {}: {e}", dst.display()))?;
    Ok(())
}

/// Downloads `url` into `dst` using `conns` parallel HTTP .
pub(crate) fn download_file_ranged(url: &str, dst: &Path, conns: usize) -> Result<u64, String> {
    download_file_ranged_min(url, dst, conns, RANGED_MIN_BYTES)
}

/// Ranged downloader with configurable minimum threshold (for testing).
pub(crate) fn download_file_ranged_min(
    url: &str,
    dst: &Path,
    conns: usize,
    min_bytes: u64,
) -> Result<u64, String> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    if conns <= 1 {
        download_file(url, dst)?;
        return Ok(fs::metadata(dst).map(|m| m.len()).unwrap_or(0));
    }
    let Some(total) = probe_content_length(url) else {
        eprintln!("glm53 streamer: probe failed for {url}, falling back to 1-stream curl");
        download_file(url, dst)?;
        return Ok(fs::metadata(dst).map(|m| m.len()).unwrap_or(0));
    };
    if total < min_bytes {
        download_file(url, dst)?;
        return Ok(fs::metadata(dst).map(|m| m.len()).unwrap_or(total));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let tmp = dst.with_extension("part");
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp)
            .map_err(|e| format!("create {}: {e}", tmp.display()))?;
        file.set_len(total)
            .map_err(|e| format!("ftruncate {} to {total}: {e}", tmp.display()))?;
        let file = Arc::new(file);
        let n_parts = (conns as u64).min(total.div_ceil(4096).max(1)) as usize;
        let chunk = total.div_ceil(n_parts as u64);

        let mut handles = Vec::with_capacity(n_parts);
        for p in 0..n_parts {
            let start = (p as u64) * chunk;
            if start >= total {
                break;
            }
            let end = ((start + chunk).min(total)) - 1;
            let expected = end - start + 1;
            let url_s = url.to_string();
            let f_arc = Arc::clone(&file);
            handles.push(std::thread::spawn(move || -> Result<(), String> {
                let range_arg = format!("{start}-{end}");
                let mut buf = vec![0u8; 1 << 20];
                let mut last_err = String::new();
                for attempt in 0..4u32 {
                    if attempt > 0 {
                        std::thread::sleep(std::time::Duration::from_secs(u64::from(attempt * 2)));
                    }
                    let mut child = match Command::new("curl")
                        .args([
                            "-fsSL",
                            "--connect-timeout",
                            "20",
                            "--speed-time",
                            "30",
                            "--speed-limit",
                            "10240",
                            "-r",
                            &range_arg,
                            &url_s,
                        ])
                        .stdout(Stdio::piped())
                        .stderr(Stdio::null())
                        .spawn()
                    {
                        Ok(c) => c,
                        Err(e) => {
                            last_err = format!("spawn curl range {range_arg}: {e}");
                            continue;
                        }
                    };
                    let Some(mut stdout) = child.stdout.take() else {
                        last_err = "missing curl stdout pipe".into();
                        let _ = child.kill();
                        let _ = child.wait();
                        continue;
                    };
                    let mut off = start;
                    let mut written = 0u64;
                    let mut io_err = None;
                    loop {
                        match stdout.read(&mut buf) {
                            Ok(0) => break,
                            Ok(n) => {
                                let mut pos = 0usize;
                                while pos < n {
                                    match f_arc.write_at(&buf[pos..n], off) {
                                        Ok(0) => {
                                            io_err = Some(format!("zero pwrite at {off}"));
                                            break;
                                        }
                                        Ok(w) => {
                                            off += w as u64;
                                            pos += w;
                                            written += w as u64;
                                        }
                                        Err(e) => {
                                            io_err = Some(format!("pwrite at {off}: {e}"));
                                            break;
                                        }
                                    }
                                }
                                if io_err.is_some() {
                                    break;
                                }
                            }
                            Err(e) => {
                                io_err = Some(format!("read range {range_arg}: {e}"));
                                break;
                            }
                        }
                    }
                    if io_err.is_some() {
                        let _ = child.kill();
                    }
                    let st = child.wait();
                    if let Some(e) = io_err {
                        last_err = e;
                        continue;
                    }
                    match st {
                        Ok(code) if code.success() && written == expected => return Ok(()),
                        Ok(code) if !code.success() => {
                            last_err = format!("curl range {range_arg} exited {code}");
                        }
                        Ok(_) => {
                            last_err = format!(
                                "range {range_arg} short: wrote {written} != expected {expected}"
                            );
                        }
                        Err(e) => {
                            last_err = format!("wait curl range {range_arg}: {e}");
                        }
                    }
                }
                Err(last_err)
            }));
        }

        let mut ranged_err: Option<String> = None;
        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if ranged_err.is_none() {
                        ranged_err = Some(e);
                    }
                }
                Err(_) => {
                    if ranged_err.is_none() {
                        ranged_err = Some("range worker panicked".into());
                    }
                }
            }
        }
        drop(file);
        if let Some(err) = ranged_err {
            let _ = fs::remove_file(&tmp);
            eprintln!("glm53 streamer: ranged download fell back ({err}); retrying single stream");
            download_file(url, dst)?;
            return Ok(fs::metadata(dst).map(|m| m.len()).unwrap_or(total));
        }
        fs::rename(&tmp, dst).map_err(|e| format!("rename {}: {e}", dst.display()))?;
        Ok(total)
    }
    #[cfg(not(unix))]
    {
        download_file(url, dst)?;
        Ok(fs::metadata(dst).map(|m| m.len()).unwrap_or(total))
    }
}

/// Streams an entire GLM-5.3 NVFP4 checkpoint shard-by-shard into `sink`.
pub fn stream_glm53<S: ShardSink>(
    src: &StreamSource,
    max_layers: Option<usize>,
    sink: &mut S,
) -> Result<(), String> {
    let (cfg_path, tok_path, idx_path, single_path, prefetch_cap) = match src {
        StreamSource::LocalDir(dir) => (
            dir.join("config.json"),
            dir.join("tokenizer.json"),
            dir.join("model.safetensors.index.json"),
            dir.join("model.safetensors"),
            1usize,
        ),
        StreamSource::Remote {
            base_url,
            stage_dir,
            prefetch,
            ..
        } => {
            fs::create_dir_all(stage_dir)
                .map_err(|e| format!("mkdir {}: {e}", stage_dir.display()))?;
            let cfg_p = stage_dir.join("config.json");
            let tok_p = stage_dir.join("tokenizer.json");
            let idx_p = stage_dir.join("model.safetensors.index.json");
            download_file(&format!("{base_url}/config.json"), &cfg_p)?;
            let _ = download_file(&format!("{base_url}/tokenizer.json"), &tok_p);
            download_file(&format!("{base_url}/model.safetensors.index.json"), &idx_p)?;
            (
                cfg_p,
                tok_p,
                idx_p,
                stage_dir.join("model.safetensors"),
                (*prefetch).max(1),
            )
        }
    };

    let cfg_json =
        fs::read_to_string(&cfg_path).map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
    let mut cfg = Glm53Config::from_json(&cfg_json)?;
    if let Some(lim) = max_layers {
        cfg.n_layers = cfg.n_layers.min(lim);
    }
    sink.on_config(&cfg_json, &cfg)?;
    if let Ok(tok_json) = fs::read_to_string(&tok_path) {
        sink.on_tokenizer(&tok_json)?;
    }

    let mut shard_keys: BTreeMap<String, Vec<String>> = BTreeMap::new();
    if idx_path.is_file() {
        let idx_txt = fs::read_to_string(&idx_path)
            .map_err(|e| format!("read {}: {e}", idx_path.display()))?;
        let root: Value =
            serde_json::from_str(&idx_txt).map_err(|e| format!("parse index json: {e}"))?;
        let wmap = root["weight_map"]
            .as_object()
            .ok_or("missing weight_map in model.safetensors.index.json")?;
        for (key, val) in wmap {
            if !is_needed_key(key, cfg.n_layers) {
                continue;
            }
            if let Some(rel) = val.as_str() {
                shard_keys
                    .entry(rel.to_string())
                    .or_default()
                    .push(key.clone());
            }
        }
    } else if single_path.is_file() {
        let sh = SingleShard::open(&single_path)?;
        let keys: Vec<String> = sh
            .entries
            .keys()
            .filter(|k| is_needed_key(k, cfg.n_layers))
            .cloned()
            .collect();
        shard_keys.insert("model.safetensors".to_string(), keys);
    } else {
        return Err("neither model.safetensors.index.json nor model.safetensors found".into());
    }

    let ordered_shards: Vec<String> = shard_keys.keys().cloned().collect();
    let total_shards = ordered_shards.len();
    eprintln!(
        "glm53 streamer: {} needed shards (layers=0..{}, skipping >= {}, prefetch={})",
        total_shards, cfg.n_layers, cfg.n_layers, prefetch_cap
    );

    // Bounded channel of capacity `prefetch_cap` keeps at most .
    let (tx, rx) = mpsc::sync_channel::<Result<(String, PathBuf, bool), String>>(prefetch_cap);
    let src_bg = src.clone();
    let shards_bg = ordered_shards.clone();
    let loader_thread = std::thread::spawn(move || {
        for (idx, rel) in shards_bg.into_iter().enumerate() {
            let item = match &src_bg {
                StreamSource::LocalDir(dir) => Ok((rel.clone(), dir.join(&rel), false)),
                StreamSource::Remote {
                    base_url,
                    stage_dir,
                    conns,
                    ..
                } => {
                    let dst = stage_dir.join(&rel);
                    let url = format!("{base_url}/{rel}");
                    let t_dl = Instant::now();
                    download_file_ranged(&url, &dst, *conns).map(|bytes| {
                        let secs = t_dl.elapsed().as_secs_f64().max(1e-6);
                        let mb_s = bytes as f64 / (1024.0 * 1024.0) / secs;
                        eprintln!(
                            "glm53 streamer: fetched [{}/{total_shards}] {rel} ({:.1} MiB in {:.1}s, {:.1} MB/s, {conns} conns)",
                            idx + 1,
                            bytes as f64 / (1024.0 * 1024.0),
                            secs,
                            mb_s
                        );
                        (rel.clone(), dst, true)
                    })
                }
            };
            if tx.send(item).is_err() {
                break;
            }
        }
    });

    let mut pending: HashMap<String, PendingTensor> = HashMap::new();
    let mut processed = 0usize;
    for msg in rx {
        let (rel, path, should_unlink) = msg?;
        processed += 1;
        eprintln!("glm53 streamer: [{processed}/{total_shards}] loading {rel}...");
        let shard = SingleShard::open(&path)?;
        process_shard(&shard, &cfg, &mut pending, sink)?;
        drop(shard);
        if should_unlink {
            let _ = fs::remove_file(&path);
        }
    }
    loader_thread
        .join()
        .map_err(|_| "shard prefetch thread panicked".to_string())?;
    if !pending.is_empty() {
        eprintln!(
            "glm53 streamer: warning: {} unmatched pending keys left",
            pending.len()
        );
    }
    sink.finish_weights()
}

pub(super) fn dequant_fp8_full(
    rows: usize,
    cols: usize,
    raw: &[u8],
    s_dtype: &str,
    s_shape: &[usize],
    s_raw: &[u8],
) -> Result<Vec<f32>, String> {
    let (sn, sk) = match s_shape {
        [a, b] => (*a, *b),
        [a] => (*a, 1),
        [] => (1, 1),
        other => return Err(format!("bad FP8 scale shape {other:?}")),
    };
    let bn = rows.div_ceil(sn).max(1);
    let bk = cols.div_ceil(sk).max(1);
    let s_f32 = if s_dtype == "F8_E8M0" || s_dtype == "U8" {
        s_raw.iter().map(|&b| ue8m0_f32(b)).collect()
    } else {
        decode_to_f32(s_dtype, s_raw)?
    };
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let sr = r / bn;
        for c in 0..cols {
            out[r * cols + c] = fp8_to_f32(raw[r * cols + c]) * s_f32[sr * sk + c / bk];
        }
    }
    Ok(out)
}

pub(super) fn decode_to_f32(dtype: &str, raw: &[u8]) -> Result<Vec<f32>, String> {
    match dtype {
        "F32" => {
            let n = raw.len() / 4;
            let mut out = vec![0.0f32; n];
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = f32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap());
            }
            Ok(out)
        }
        "BF16" => {
            let n = raw.len() / 2;
            let mut out = vec![0.0f32; n];
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = bf16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
            }
            Ok(out)
        }
        "F16" => {
            let n = raw.len() / 2;
            let mut out = vec![0.0f32; n];
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
            }
            Ok(out)
        }
        other => Err(format!("cannot decode `{other}` to f32")),
    }
}

pub(super) fn decode_to_bf16(dtype: &str, raw: &[u8]) -> Result<Vec<u16>, String> {
    if dtype == "BF16" {
        let n = raw.len() / 2;
        let mut out = vec![0u16; n];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
        }
        return Ok(out);
    }
    let f = decode_to_f32(dtype, raw)?;
    Ok(f.into_iter().map(f32_to_bf16).collect())
}
