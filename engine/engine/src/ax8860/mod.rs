//! Multi-model AX8860P dispatcher and `Host` adapter for `tesserax serve`.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use tessera_ax8860_rt::arch::{AxArch, AxModelSpec};
use tessera_ax8860_rt::axcl::{AxclHostRuntime, axcl_present};
use tessera_ax8860_rt::bridge::{AxCluster, AxclHostBridge};
use tessera_engine_batch::{Host, ends};
use tessera_engine_forward::BoundedKvPlan;
use tessera_engine_forward::variants::Buckets;
use tessera_engine_hooks::kept::Kept;
use tessera_engine_hooks::lanes::Lanes;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Allowed, Edit, Error, Head, Hooks, Row};
use tessera_engine_settings::{Pick, Settings};
use tessera_lower::{Plan, Slot, Weight};
use tessera_run::{GpuError, Profile, Run, SampleRow};

#[cfg(test)]
mod ax8860_test;

/// Many answers over an AX8860P single-chip or 4-chip cluster.
pub type AxBatch<'a> = tessera_engine_batch::Batch<'a, AxEngine>;

/// Parked answers awaiting an AX8860P engine reload.
pub type AxParked = tessera_engine_batch::Parked<AxEngine>;

/// Configuration for opening a multi-model AX8860P serving engine.
#[derive(Clone, Debug)]
pub struct AxConfig {
    pub model_dir: PathBuf,
    pub max_batch: usize,
    pub max_seq: usize,
    pub max_layers: Option<usize>,
    pub mtp: bool,
    pub profile: bool,
}

/// Pluggable per-architecture AX8860P execution backend.
pub(crate) trait AxModelRunner: Send {
    #[cfg(test)]
    fn arch(&self) -> AxArch;
    fn device_label(&self) -> String;
    fn eos_token_id(&self) -> u32;
    fn max_batch(&self) -> usize;
    fn max_seq(&self) -> usize;
    fn bytes(&self) -> u64;
    fn memory(&self) -> u64;
    fn has_mtp(&self) -> bool {
        false
    }
    fn reset_slot(&mut self, slot: usize) -> Result<(), String>;
    fn step_batch(&mut self, active: &[(usize, u32, usize)]) -> Result<Vec<u32>, String>;
    fn step_spec_decode(&mut self, slot: usize, tok: u32, pos: usize) -> Result<Vec<u32>, String> {
        self.step_batch(&[(slot, tok, pos)])
    }
}

/// Returns whether `model_dir` matches a supported AX8860P architecture.
pub fn can_serve(model_dir: &Path) -> bool {
    AxArch::detect(model_dir).is_ok()
}

/// Returns the default max batch size for `model_dir`.
pub fn default_max_batch(model_dir: &Path) -> Result<usize, String> {
    Ok(AxArch::detect(model_dir)?.spec().default_max_batch)
}

/// Reads an optional AX8860 worker binary override from env.
#[allow(
    clippy::disallowed_methods,
    reason = "TESSERA_AX8860_WORKER overrides the device worker binary path"
)]
fn env_worker() -> Option<String> {
    std::env::var("TESSERA_AX8860_WORKER")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Reads the NeuLink C2C channel count override from env.
#[allow(
    clippy::disallowed_methods,
    reason = "TESSERA_AX8860_C2C_CHANNELS tunes C2C link channels"
)]
fn env_c2c_channels() -> u8 {
    std::env::var("TESSERA_AX8860_C2C_CHANNELS")
        .ok()
        .and_then(|s| s.trim().parse::<u8>().ok())
        .unwrap_or(2)
        .clamp(1, 2)
}

/// Auto-detects the architecture and resolves its worker binary.
pub(crate) fn resolve_arch(cfg: &AxConfig) -> Result<(AxArch, AxModelSpec, String), String> {
    let arch = AxArch::detect(&cfg.model_dir)?;
    let spec = arch.spec();
    let worker = env_worker().unwrap_or_else(|| spec.default_worker.to_string());
    Ok((arch, spec, worker))
}

fn ax_err(msg: String) -> Error {
    Error::Run(tessera_run::Error::Gpu(GpuError::Ax8860(msg)))
}

/// Groups rows by slot in first-seen order.
pub(crate) fn group_rows(rows: &[Row]) -> Vec<(usize, VecDeque<(u32, usize)>)> {
    let mut groups: Vec<(usize, VecDeque<(u32, usize)>)> = Vec::new();
    for r in rows {
        let slot = r.slot as usize;
        if let Some((_, q)) = groups.iter_mut().find(|(s, _)| *s == slot) {
            q.push_back((r.token, r.position as usize));
        } else {
            let mut q = VecDeque::new();
            q.push_back((r.token, r.position as usize));
            groups.push((slot, q));
        }
    }
    groups
}

/// Maps per-slot predictions into `ends(rows)` pick order.
pub(crate) fn order_picks(rows: &[Row], preds: &[(usize, u32)]) -> Result<Vec<u32>, Error> {
    let end_idx = ends(rows);
    let mut out = Vec::with_capacity(end_idx.len());
    for idx in end_idx {
        let slot = rows[idx as usize].slot as usize;
        let tok = preds
            .iter()
            .find(|(s, _)| *s == slot)
            .map(|&(_, t)| t)
            .ok_or(Error::Rows)?;
        out.push(tok);
    }
    Ok(out)
}

/// Generic AXCL worker bridge runner for MaixBlade 4-chip models.
struct BridgeRunner {
    spec: AxModelSpec,
    bridge: AxclHostBridge,
    max_batch: usize,
    max_seq: usize,
    mtp: bool,
    bytes: u64,
}

impl BridgeRunner {
    fn open(arch: AxArch, spec: AxModelSpec, worker: &str, cfg: &AxConfig) -> Result<Self, String> {
        let rt = AxclHostRuntime::open()?;
        let max_batch = cfg.max_batch.clamp(1, spec.default_max_batch.max(1));
        let max_seq = cfg.max_seq.max(64);
        let mut args = vec![
            "--model".into(),
            cfg.model_dir.display().to_string(),
            "--max-seq".into(),
            max_seq.to_string(),
        ];
        match arch {
            AxArch::Qwen4 => {}
            AxArch::DeepSeekV41 => {
                args.push("--comm".into());
                args.push("c2c".into());
                args.push("--max-batch".into());
                args.push(max_batch.to_string());
                args.push("--c2c-channels".into());
                args.push(env_c2c_channels().to_string());
                if cfg.mtp {
                    args.push("--mtp".into());
                }
            }
            AxArch::Glm53 => {
                args.push("--comm".into());
                args.push("c2c".into());
                if let Some(layers) = cfg.max_layers {
                    args.push("--max-layers".into());
                    args.push(layers.to_string());
                }
            }
        }
        let bridge = AxclHostBridge::launch(rt, worker, &args, 120_000)?;
        let bytes = spec.cluster_mem_bytes * 3 / 4;
        Ok(Self {
            spec,
            bridge,
            max_batch,
            max_seq,
            mtp: cfg.mtp && arch == AxArch::DeepSeekV41,
            bytes,
        })
    }
}

impl AxModelRunner for BridgeRunner {
    #[cfg(test)]
    fn arch(&self) -> AxArch {
        self.spec.arch
    }

    fn device_label(&self) -> String {
        let mtp = if self.mtp { ", mtp" } else { "" };
        format!(
            "ax8860 ({}, {}x AX8860P, B<={}{mtp})",
            self.spec.name,
            self.bridge.world_size(),
            self.max_batch
        )
    }

    fn eos_token_id(&self) -> u32 {
        self.spec.default_eos_token_id
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn bytes(&self) -> u64 {
        self.bytes
    }

    fn memory(&self) -> u64 {
        self.spec.cluster_mem_bytes
    }

    fn has_mtp(&self) -> bool {
        self.mtp
    }

    fn reset_slot(&mut self, _slot: usize) -> Result<(), String> {
        self.bridge.reset_kv()
    }

    fn step_batch(&mut self, active: &[(usize, u32, usize)]) -> Result<Vec<u32>, String> {
        let mut out = Vec::with_capacity(active.len());
        for &(_slot, tok, pos) in active {
            let res = self.bridge.step_token(tok, pos)?;
            out.push(res.token_id);
        }
        Ok(out)
    }
}

/// Dispatches `cfg` to Qwen4, DeepSeek-V4.1, or GLM-5.3 on AX8860P.
fn open_default_runner(cfg: &AxConfig) -> Result<Box<dyn AxModelRunner>, String> {
    let (arch, spec, worker) = resolve_arch(cfg)?;
    if arch == AxArch::Qwen4 && !axcl_present() {
        return Err(format!(
            "qwen4 single-chip runner requires AX8860P local worker `{worker}`"
        ));
    }
    Ok(Box::new(BridgeRunner::open(arch, spec, &worker, cfg)?))
}

/// Multi-model AX8860P engine implementing `Hooks` and `Host`.
pub struct AxEngine {
    runner_impl: Box<dyn AxModelRunner>,
    host_run: Box<dyn Run>,
    spec_buf: Vec<VecDeque<(u32, usize, u32)>>,
}

impl AxEngine {
    /// Detects the checkpoint architecture and opens its AX8860P runner.
    pub fn open(cfg: &AxConfig) -> Result<Self, Error> {
        let runner = open_default_runner(cfg).map_err(ax_err)?;
        Self::from_runner(runner)
    }

    /// Wraps any pluggable `AxModelRunner` into an `AxEngine`.
    pub(crate) fn from_runner(runner_impl: Box<dyn AxModelRunner>) -> Result<Self, Error> {
        let host_settings = Settings {
            backend: Pick::Host,
            ..Settings::default()
        };
        let host_run = tessera_run::open(Plan::default(), &host_settings)?;
        let max_batch = runner_impl.max_batch().max(1);
        let spec_buf = (0..max_batch).map(|_| VecDeque::new()).collect();
        Ok(Self {
            runner_impl,
            host_run,
            spec_buf,
        })
    }

    #[cfg(test)]
    pub(crate) fn arch(&self) -> AxArch {
        self.runner_impl.arch()
    }

    pub fn device(&self) -> String {
        self.runner_impl.device_label()
    }

    pub fn eos_token_id(&self) -> u32 {
        self.runner_impl.eos_token_id()
    }

    pub fn bytes(&self) -> u64 {
        self.runner_impl.bytes()
    }

    pub fn memory(&self) -> u64 {
        self.runner_impl.memory()
    }

    fn step_rows(&mut self, rows: &[Row], allow_spec: bool) -> Result<Vec<u32>, Error> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let max_batch = self.runner_impl.max_batch();
        let max_seq = self.runner_impl.max_seq();
        let mut groups = group_rows(rows);
        for (slot, q) in &groups {
            if *slot >= max_batch {
                return Err(Error::RowPlace);
            }
            if let Some(&(_, pos)) = q.front()
                && pos == 0
            {
                self.spec_buf[*slot].clear();
                self.runner_impl.reset_slot(*slot).map_err(ax_err)?;
            }
        }
        let mut preds: Vec<(usize, u32)> = Vec::with_capacity(groups.len());
        loop {
            let mut active: Vec<(usize, u32, usize)> = Vec::new();
            let mut more_after = false;
            for (slot, q) in &mut groups {
                if let Some((tok, pos)) = q.pop_front() {
                    active.push((*slot, tok, pos));
                    if !q.is_empty() {
                        more_after = true;
                    }
                }
            }
            if active.is_empty() {
                break;
            }
            if allow_spec
                && self.runner_impl.has_mtp()
                && !more_after
                && active.len() == 1
                && active[0].2 > 0
                && active[0].2 + 8 < max_seq
                && self.spec_buf[active[0].0].is_empty()
            {
                let (slot, tok, pos) = active[0];
                let emitted = self
                    .runner_impl
                    .step_spec_decode(slot, tok, pos)
                    .map_err(ax_err)?;
                if !emitted.is_empty() {
                    for i in 1..emitted.len() {
                        self.spec_buf[slot].push_back((emitted[i - 1], pos + i, emitted[i]));
                    }
                    set_pred(&mut preds, slot, emitted[0]);
                    continue;
                }
            }
            let mut to_run: Vec<(usize, u32, usize)> = Vec::with_capacity(active.len());
            for (slot, tok, pos) in active {
                if let Some(&(exp_t, exp_p, pred_t)) = self.spec_buf[slot].front()
                    && exp_t == tok
                    && exp_p == pos
                {
                    self.spec_buf[slot].pop_front();
                    set_pred(&mut preds, slot, pred_t);
                    continue;
                }
                self.spec_buf[slot].clear();
                to_run.push((slot, tok, pos));
            }
            if !to_run.is_empty() {
                let ids = self.runner_impl.step_batch(&to_run).map_err(ax_err)?;
                for ((slot, _, _), id) in to_run.into_iter().zip(ids) {
                    set_pred(&mut preds, slot, id);
                }
            }
        }
        order_picks(rows, &preds)
    }
}

fn set_pred(preds: &mut Vec<(usize, u32)>, slot: usize, tok: u32) {
    if let Some((_, cur)) = preds.iter_mut().find(|(s, _)| *s == slot) {
        *cur = tok;
    } else {
        preds.push((slot, tok));
    }
}

impl Hooks for AxEngine {
    fn context(&self) -> usize {
        self.runner_impl.max_seq()
    }
    fn slots(&self) -> usize {
        self.runner_impl.max_batch()
    }
    fn words(&self) -> Option<usize> {
        None
    }
    fn edits_fit(&self, _n: usize) -> bool {
        false
    }
    fn stateful(&self) -> bool {
        true
    }
    fn tap_width(&self) -> Option<usize> {
        None
    }
    fn draft_taps(&self) -> Result<usize, Error> {
        Err(Error::Taps)
    }
    fn rank(&self) -> Option<u32> {
        None
    }
    fn lanes(&self) -> Option<&Lanes> {
        None
    }
    fn lanes_mut(&mut self) -> Option<&mut Lanes> {
        None
    }
    fn runner(&self) -> &dyn Run {
        self.host_run.as_ref()
    }
    fn copy_from(&mut self, _d: Slot, _o: usize, _s: u64, _b: usize) -> Result<(), Error> {
        Err(Error::Rows)
    }
    fn edited(&self, _a: &[&Allowed], _e: &[&[Edit]]) -> Result<Head, Error> {
        Err(Error::Mask)
    }
    fn settle(&mut self) -> Result<(), Error> {
        Ok(())
    }
    fn told(&mut self, _mine: &[u8]) -> Result<Option<Vec<u8>>, Error> {
        Ok(None)
    }
    fn take_held(&mut self) -> Option<Profile> {
        None
    }
    fn sync(&mut self, stopped: bool, _hash: u32) -> Result<bool, Error> {
        Ok(stopped)
    }
    fn commit(&mut self, _rows: usize) -> Result<(), Error> {
        Ok(())
    }
    fn grow_kept_local(&mut self, _kept: &mut Kept, _rows: &[Row]) -> Result<(), Error> {
        Ok(())
    }
    fn copy_kept_pages(
        &mut self,
        _page: usize,
        _copies: &[tessera_kv::PageCopy],
        _sparse: Option<bool>,
    ) -> Result<(), Error> {
        Ok(())
    }
    fn restore_kv(
        &mut self,
        _kept: Option<&mut Kept>,
        _slot: u32,
        _tokens: &[u32],
        skip: usize,
        _lead: bool,
    ) -> Result<usize, Error> {
        Ok(skip)
    }
    fn spill_kv(&mut self, _kept: Option<&Kept>, _slot: u32, _history: &[u32], _lead: bool) {}
    fn fill_local(&mut self, rows: &[Row]) -> Result<(), Error> {
        self.step_rows(rows, false).map(|_| ())
    }
    fn step_taps_only(&mut self, _rows: &[Row]) -> Result<tessera_engine_hooks::TapsBuf, Error> {
        Err(Error::Taps)
    }
    fn step_verify_rows(
        &mut self,
        _rows: &[Row],
        _picks: &[tessera_engine_hooks::Pick],
    ) -> Result<
        (
            tessera_engine_hooks::VerifyOut,
            tessera_engine_hooks::TapsBuf,
        ),
        Error,
    > {
        Err(Error::Taps)
    }
    fn prefill_pick(
        &mut self,
        _rows: &[Row],
        _sampler: &mut Sampler,
    ) -> Result<(u32, tessera_engine_hooks::TapsBuf), Error> {
        Err(Error::Taps)
    }
    fn logits_local(
        &mut self,
        _rows: &[Row],
        _picks: &[u32],
        _taps: bool,
        _peek: bool,
    ) -> Result<(Vec<f32>, usize, Option<tessera_engine_hooks::TapsBuf>), Error> {
        Err(Error::Scores)
    }
    fn launch_local(
        &mut self,
        rows: &[Row],
        _picks: &[u32],
        _head: Head,
        _taps: bool,
        _peek: bool,
    ) -> Result<(Vec<u32>, Option<tessera_engine_hooks::TapsBuf>), Error> {
        Ok((self.step_rows(rows, true)?, None))
    }
}

impl Host for AxEngine {
    type Profile = ();

    fn fill(&mut self, rows: &[Row]) -> Result<(), Error> {
        self.step_rows(rows, false).map(|_| ())
    }
    fn fill_early(&mut self, rows: &[Row]) -> Result<(), Error> {
        self.fill(rows)
    }
    fn last(&mut self, rows: &[Row]) -> Result<Vec<u32>, Error> {
        self.step_rows(rows, true)
    }
    fn last_sampled(&mut self, rows: &[Row], _params: &[SampleRow]) -> Result<Vec<u32>, Error> {
        self.step_rows(rows, true)
    }
    fn last_logits(&mut self, _rows: &[Row]) -> Result<(Vec<f32>, usize), Error> {
        Err(Error::Scores)
    }
    fn last_edited(
        &mut self,
        _rows: &[Row],
        _allowed: &[Allowed],
        _edits: &[&[Edit]],
    ) -> Result<Vec<u32>, Error> {
        Err(Error::Mask)
    }
    fn guided(
        &mut self,
        _rows: &[Row],
        _allowed: &[Allowed],
        _sparse: bool,
    ) -> Result<Vec<u32>, Error> {
        Err(Error::Mask)
    }
    fn scores(
        &mut self,
        _rows: &[Row],
        _picks: &[u32],
        _ids: &[Vec<u32>],
    ) -> Result<Vec<Vec<f32>>, Error> {
        Err(Error::Scores)
    }
    fn logits_for(&mut self, _rows: &[Row], _picks: &[u32]) -> Result<(Vec<f32>, usize), Error> {
        Err(Error::Scores)
    }
    fn edits_for_device(&self, _edits: &[Edit]) -> bool {
        false
    }
    fn narrow_logits(&self) -> bool {
        false
    }
    fn can_sample_rows(&self) -> bool {
        true
    }
    fn exact_sampled(&self) -> bool {
        false
    }
    fn chunk_at(&self, asked: Option<usize>, _decoding: usize) -> usize {
        asked.unwrap_or(64).max(1)
    }
    fn prefill_rows(&self, _decoding: usize) -> Option<usize> {
        None
    }
    fn prompt_lp_mib(&self, _decoding: usize) -> usize {
        0
    }
    fn tail_fold(&self, _decoding: usize) -> (usize, usize) {
        (0, 0)
    }
    fn pad_cut(&self, _decoding: usize) -> bool {
        false
    }
    fn grow_percent(&self, _decoding: usize) -> usize {
        0
    }
    fn keep_percent(&self) -> usize {
        0
    }
    fn fold_cap(&self) -> usize {
        self.runner_impl.max_batch()
    }
    fn row_buckets(&self) -> Buckets {
        Buckets::PLAIN
    }
    fn order_by(&self) -> Box<dyn Fn(usize) -> bool> {
        Box::new(|_| false)
    }
    fn decode_steps_by(&self) -> Box<dyn Fn(usize) -> usize> {
        Box::new(|_| 0)
    }
    fn sync_kv_pool(&mut self, _pages: usize) -> Result<usize, Error> {
        Ok(0)
    }
    fn bounded_plan(&self) -> Option<&BoundedKvPlan> {
        None
    }
    fn rewind_bounded(&mut self, _slot: u32, _rows: usize) -> bool {
        false
    }
    fn reset_slot(&mut self, slot: u32) {
        let s = slot as usize;
        if let Some(q) = self.spec_buf.get_mut(s) {
            q.clear();
        }
        let _ = self.runner_impl.reset_slot(s);
    }
    fn bounded_frame_rows<'r>(&self, rows: &'r [Row]) -> Cow<'r, [Row]> {
        Cow::Borrowed(rows)
    }
    fn copy_state(&mut self, _slot: u32, _snap: u32, _save: bool) -> Result<bool, Error> {
        Ok(false)
    }
    fn restore_state(&mut self, _dst: u32, _src: u32, _snap: u32) -> Result<bool, Error> {
        Ok(false)
    }
    fn clear_state_snaps(&mut self, _slot: u32, _keep: &[u32]) {}
    fn seed_ple(&mut self, _slot: u32, _prefix: &[u32]) {}
    fn hint_next_ple(&mut self, _rows: Vec<Row>) {}
    fn grow_kept(&mut self, _kept: &mut Kept, _rows: &[Row]) -> Result<(), Error> {
        Ok(())
    }
    fn restore_slot_kv(
        &mut self,
        _kept: Option<&mut Kept>,
        _slot: u32,
        _tokens: &[u32],
        skip: usize,
        _lead: bool,
    ) -> Result<usize, Error> {
        Ok(skip)
    }
    fn copy_slot_mark(
        &mut self,
        _slot: u32,
        _upto: usize,
        _bytes: &mut [u8],
        _save: bool,
    ) -> Result<bool, Error> {
        Ok(false)
    }
    fn host_snap_fits(&self, _n: usize) -> bool {
        false
    }
    fn check_prompt_budget(&mut self, _p: usize, _r: usize, _f: bool) -> Result<(), Error> {
        Ok(())
    }
    fn park_profile(&mut self) -> Result<Option<()>, Error> {
        Ok(None)
    }
    fn resume_profile(&mut self, _parked: ()) {}
    fn bytes(&self) -> u64 {
        AxEngine::bytes(self)
    }
    fn load_weight(&mut self, _at: u32, _w: &Weight) -> Result<(), Error> {
        Ok(())
    }
    fn ready(&mut self) -> Result<(), Error> {
        Ok(())
    }
}
