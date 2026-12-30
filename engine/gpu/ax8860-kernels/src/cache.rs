//! Deterministic on-disk cache for compiled AX8860P resident bundles.

use crate::arch::ModelArchConfig;
use crate::compile::{TINYC_VERSION, compile_resident};
use crate::spec::KernelKnobs;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Composite cache key for a compiled resident `.neu` bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheKey {
    pub arch_hash: u64,
    pub tp_ranks: u32,
    pub rank: u32,
    pub batch_bucket: u32,
    pub knobs_hash: u64,
    pub tinyc_version: String,
}

impl CacheKey {
    /// Derives a cache key from architecture, rank, batch, and knobs.
    pub fn new(arch: &ModelArchConfig, rank: u32, batch_bucket: u32, knobs: &KernelKnobs) -> Self {
        Self {
            arch_hash: arch.arch_hash(),
            tp_ranks: arch.tp_ranks,
            rank,
            batch_bucket,
            knobs_hash: knobs.knobs_hash(),
            tinyc_version: TINYC_VERSION.to_owned(),
        }
    }

    /// Returns a filesystem-safe deterministic stem for this key.
    pub fn file_stem(&self) -> String {
        let ver = self.tinyc_version.replace('.', "_");
        format!(
            "ax8860_{:016x}_tp{}_r{}_b{}_k{:016x}_tc{}",
            self.arch_hash, self.tp_ranks, self.rank, self.batch_bucket, self.knobs_hash, ver
        )
    }
}

/// Content-addressed disk cache for compiled resident `.neu` artifacts.
#[derive(Clone, Debug)]
pub struct DiskCache {
    dir: PathBuf,
}

impl DiskCache {
    /// Creates a disk cache rooted at `dir`.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// Returns the `.neu` artifact path for a cache key.
    pub fn neu_path(&self, key: &CacheKey) -> PathBuf {
        self.dir.join(format!("{}.neu", key.file_stem()))
    }

    /// Loads a cached `.neu` or compiles and stores atomically.
    pub fn load_or_compile(
        &self,
        arch: &ModelArchConfig,
        rank: u32,
        batch_bucket: u32,
        knobs: &KernelKnobs,
    ) -> Result<(Vec<u8>, bool), String> {
        let key = CacheKey::new(arch, rank, batch_bucket, knobs);
        let path = self.neu_path(&key);
        if path.exists() {
            let bytes =
                fs::read(&path).map_err(|e| format!("read cache {}: {e}", path.display()))?;
            return Ok((bytes, true));
        }
        let spec = arch.build_spec(batch_bucket, rank, knobs)?;
        let bundle = compile_resident(&spec)?;
        let neu = bundle.to_neu()?;
        fs::create_dir_all(&self.dir)
            .map_err(|e| format!("create cache dir {}: {e}", self.dir.display()))?;
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self.dir.join(format!(
            "{}.{}.{}.tmp",
            key.file_stem(),
            std::process::id(),
            seq
        ));
        fs::write(&tmp, &neu).map_err(|e| format!("write temp cache {}: {e}", tmp.display()))?;
        fs::rename(&tmp, &path).map_err(|e| format!("rename cache {}: {e}", path.display()))?;
        Ok((neu, false))
    }

    /// Compiles or loads every batch bucket configured in `knobs`.
    pub fn compile_buckets(
        &self,
        arch: &ModelArchConfig,
        rank: u32,
        knobs: &KernelKnobs,
    ) -> Result<Vec<(u32, Vec<u8>)>, String> {
        knobs.validate()?;
        let mut out = Vec::with_capacity(knobs.batch_buckets.len());
        for &batch in &knobs.batch_buckets {
            let (neu, _) = self.load_or_compile(arch, rank, batch, knobs)?;
            out.push((batch, neu));
        }
        Ok(out)
    }
}
