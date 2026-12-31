//! AX8860P 4-chip C2C cluster wrapped as a batch `Host`.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use tessera_ax8860_ds41::tune::{
    Ds41Tune, TierTune, tier_exp_slices, tier_prog_kb, valid_exp_joined,
};
use tessera_ax8860_ds41::turbo_host::{Ds41TurboCluster, TurboHostCfg};
use tessera_ax8860_ds41::turbo_proto::COMM_C2C;
use tessera_engine_batch::{Host, ends};
use tessera_engine_forward::BoundedKvPlan;
use tessera_engine_forward::variants::Buckets;
use tessera_engine_hooks::kept::Kept;
use tessera_engine_hooks::lanes::Lanes;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Allowed, Edit, Error, Head, Hooks, Row};
use tessera_engine_settings::{Pick, Settings};
use tessera_lower::{Knobs, Plan, Slot, Weight};
use tessera_run::{GpuError, Profile, Run, SampleRow};

/// Default worker binary name for AXCL userworker launch.
pub(crate) const DEFAULT_AX_WORKER: &str = "ax8860_ds41_worker";

#[cfg(test)]
mod ax8860_test;

/// Four 120 GiB AX8860P CMM banks on MaixBlade.
const AX_CLUSTER_MEM: u64 = 480u64 << 30;

/// Many answers over an AX8860P 4-chip cluster.
pub type AxBatch<'a> = tessera_engine_batch::Batch<'a, AxEngine>;

/// Parked answers awaiting an AX8860P cluster reload.
pub type AxParked = tessera_engine_batch::Parked<AxEngine>;

/// Active AX8860P clusters tracked for clean SIGINT shutdown.
type ClusterSlot = Arc<Mutex<Option<Ds41TurboCluster>>>;
type ClusterWeak = Weak<Mutex<Option<Ds41TurboCluster>>>;

fn active_clusters() -> &'static Mutex<Vec<ClusterWeak>> {
    static ACTIVE: OnceLock<Mutex<Vec<ClusterWeak>>> = OnceLock::new();
    ACTIVE.get_or_init(|| Mutex::new(Vec::new()))
}

/// Closes active AX8860P clusters and GPU runtimes before exit.
pub fn close_gpu(settings: &Settings) -> Result<(), String> {
    let list = {
        let mut guard = active_clusters().lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    };
    for weak in list {
        if let Some(slot) = weak.upgrade() {
            let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(mut cluster) = guard.take() {
                cluster.shutdown();
            }
        }
    }
    tessera_run::close_gpu(settings)
}

/// Idle parking handle for an active AX8860P cluster.
#[derive(Clone)]
pub struct AxIdle(ClusterSlot);

impl AxIdle {
    /// Parks resident NPU tasks when no requests are active.
    pub fn park(&self) -> Result<(), Error> {
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cluster) = guard.as_mut() {
            cluster.park_resident().map_err(ax_err)?;
        }
        Ok(())
    }
}

tessera_lower::knob_table! {
    kernel "ax8860_ds41" as AxDs41Knobs;
    c2c_channels = 2, knob 1..=2;
    up_buffers = 3, knob 1..=8;
    down_buffers = 3, knob 1..=8;
    pipe_buffers = 4, knob 1..=8;
    attn_out_early = 4, knob 0..=10;
    attn_out_abufs = 2, knob 1..=4;
    attn_short_window = 256, knob 0..=512;
    attn_split_cores = 1, knob 0..=1;
    exp_lo = 0, knob 0..=1024;
    exp_hi = 0, knob 0..=1024;
    exp_joined = 40, knob 1..=40;
    prog_kb = 0, knob 0..=4096;
    prefill_chunk_rows = 0, knob 0..=65536;
    resident_refresh_secs = 20, knob 1..=55;
    engram_ram_margin_gib = 16, knob 1..=256;
}

/// Resolves AX8860P DS4.1 runtime and kernel-compile knobs.
pub fn ax_tune(knobs: &Knobs) -> Ds41Tune {
    let g = AxDs41Knobs::of(knobs);
    let mut tiers = Vec::with_capacity(6);
    for b in [1usize, 2, 4, 6, 8, 16] {
        let scoped = knobs.for_plan(Some(b as u64), "ax8860");
        let tk = AxDs41Knobs::of(&scoped);
        let (def_lo, def_hi) = tier_exp_slices(b);
        let raw_lo = tk.exp_lo();
        let raw_hi = tk.exp_hi();
        let raw_pkb = tk.prog_kb();
        let lo = if raw_lo > 0 { raw_lo } else { def_lo };
        let hi = if raw_hi > 0 { raw_hi } else { def_hi }.max(lo);
        let pkb = if raw_pkb > 0 {
            raw_pkb
        } else {
            tier_prog_kb(b)
        };
        tiers.push(TierTune {
            batch: b as u16,
            exp_lo: (lo.next_multiple_of(4)) as u16,
            exp_hi: (hi.next_multiple_of(4)) as u16,
            exp_joined: valid_exp_joined(tk.exp_joined()) as u16,
            prog_kb: pkb.clamp(512, 4096) as u16,
        });
    }
    let short_raw = g.attn_short_window();
    let attn_short_window = if short_raw == 0 {
        0
    } else if short_raw <= 256 {
        256
    } else {
        512
    };
    Ds41Tune {
        c2c_channels: g.c2c_channels().clamp(1, 2) as u8,
        up_buffers: g.up_buffers().clamp(1, 8) as u8,
        down_buffers: g.down_buffers().clamp(1, 8) as u8,
        pipe_buffers: g.pipe_buffers().clamp(1, 8) as u8,
        attn_out_early: g.attn_out_early().min(10) as u8,
        attn_out_abufs: g.attn_out_abufs().clamp(1, 4) as u8,
        attn_short_window,
        attn_split_cores: g.attn_split_cores().min(1) as u8,
        prefill_chunk_rows: g.prefill_chunk_rows() as u32,
        resident_refresh_secs: g.resident_refresh_secs().clamp(1, 55) as u16,
        engram_ram_margin_gib: g.engram_ram_margin_gib().clamp(1, 256) as u16,
        tiers,
    }
}

/// Configuration for opening an AX8860P serving engine.
#[derive(Clone, Debug)]
pub struct AxConfig {
    pub model_dir: PathBuf,
    pub worker_bin: String,
    pub max_batch: usize,
    pub max_seq: usize,
    pub max_layers: Option<usize>,
    pub c2c_channels: u8,
    pub mtp: bool,
    pub mtp_steps: usize,
    pub profile: bool,
    pub tune: Ds41Tune,
}

/// Discovers a worker executable in standard locations.
pub(crate) fn discover_worker(name: &str) -> String {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join(name);
        if sibling.is_file() {
            return sibling.to_string_lossy().into_owned();
        }
    }
    for dir in ["/usr/local/bin", "/usr/bin"] {
        let candidate = PathBuf::from(dir).join(name);
        if candidate.is_file() {
            return candidate.to_string_lossy().into_owned();
        }
    }
    name.to_string()
}

/// Discovers the default worker executable in standard locations.
pub fn resolve_ax_worker() -> String {
    discover_worker(DEFAULT_AX_WORKER)
}

/// Wraps an AX8860P driver error into `tessera_engine_hooks::Error`.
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

/// Four-chip AX8860P cluster implementing `Hooks` and `Host`.
pub struct AxEngine {
    cluster: ClusterSlot,
    runner: Box<dyn Run>,
    n_layers: usize,
    eos_id: u32,
    max_batch: usize,
    max_seq: usize,
    prefill_chunk_rows: usize,
    mtp: bool,
    spec_buf: Vec<VecDeque<(u32, usize, u32)>>,
}

impl Drop for AxEngine {
    fn drop(&mut self) {
        let mut guard = self.cluster.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut cluster) = guard.take() {
            cluster.shutdown();
        }
    }
}

impl AxEngine {
    /// Streams weights over 4-chip HDMA and starts on-chip workers.
    pub fn open(cfg: &AxConfig) -> Result<Self, Error> {
        let max_batch = cfg.max_batch.clamp(1, 16);
        let max_seq = cfg.max_seq.max(64);
        let host_cfg = TurboHostCfg {
            model_dir: cfg.model_dir.clone(),
            worker_bin: cfg.worker_bin.clone(),
            lib_path: None,
            devices: None,
            max_batch,
            max_seq,
            max_layers: cfg.max_layers,
            bos_guard: false,
            comm_mode: COMM_C2C,
            c2c_channels: cfg.c2c_channels.clamp(1, 2),
            require_1hop: false,
            debug_layer0: false,
            profile: cfg.profile,
            mtp: cfg.mtp,
            mtp_steps: cfg.mtp_steps,
            worker_threads: 12,
            cache_dir: String::from("/tmp/tessera-ds41-cache"),
            tune: cfg.tune.clone(),
        };
        let cluster = Ds41TurboCluster::start(&host_cfg).map_err(ax_err)?;
        let n_layers = cluster.n_layers();
        let eos_id = cluster.eos_token_id();
        let mtp = cfg.mtp && cluster.has_mtp();
        let slot: ClusterSlot = Arc::new(Mutex::new(Some(cluster)));
        {
            let mut list = active_clusters().lock().unwrap_or_else(|e| e.into_inner());
            list.retain(|w| w.strong_count() > 0);
            list.push(Arc::downgrade(&slot));
        }
        let host_settings = Settings {
            backend: Pick::Host,
            ..Settings::default()
        };
        let runner = tessera_run::open(Plan::default(), &host_settings)?;
        let spec_buf = (0..max_batch).map(|_| VecDeque::new()).collect();
        Ok(Self {
            cluster: slot,
            runner,
            n_layers,
            eos_id,
            max_batch,
            max_seq,
            prefill_chunk_rows: cfg.tune.prefill_chunk_rows as usize,
            mtp,
            spec_buf,
        })
    }

    /// Idle parking handle for stopping resident tasks between requests.
    pub fn idle_handle(&self) -> AxIdle {
        AxIdle(Arc::clone(&self.cluster))
    }

    /// Human-readable cluster summary.
    pub fn device(&self) -> String {
        let mtp = if self.mtp { ", mtp" } else { "" };
        format!(
            "ax8860 (4x AX8860P C2C, {}L, B<={}{mtp})",
            self.n_layers, self.max_batch
        )
    }

    /// Model end-of-sequence token id.
    pub fn eos_token_id(&self) -> u32 {
        self.eos_id
    }

    /// Estimated CMM bytes held across the four chips.
    pub fn bytes(&self) -> u64 {
        (self.n_layers as u64).saturating_mul(8_000_000_000)
    }

    /// Total cluster CMM capacity across the four chips.
    pub fn memory(&self) -> u64 {
        AX_CLUSTER_MEM
    }

    /// Executes `rows` across active slots, returning predictions in `ends(rows)` order.
    fn step_rows(&mut self, rows: &[Row], allow_spec: bool) -> Result<Vec<u32>, Error> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let mut guard = self.cluster.lock().unwrap_or_else(|e| e.into_inner());
        let cluster = guard
            .as_mut()
            .ok_or_else(|| ax_err("AX8860P cluster already closed".into()))?;
        let mut groups = group_rows(rows);
        for (slot, q) in &groups {
            if *slot >= self.max_batch {
                return Err(Error::RowPlace);
            }
            if let Some(&(_, pos)) = q.front()
                && pos == 0
            {
                self.spec_buf[*slot].clear();
                cluster.reset_slot(*slot).map_err(ax_err)?;
            }
        }
        let mut preds: Vec<(usize, u32)> = Vec::with_capacity(groups.len());
        loop {
            let live_groups = groups.iter().filter(|(_, q)| !q.is_empty()).count();
            if live_groups == 0 {
                break;
            }
            if live_groups == 1 && !self.mtp && self.max_batch >= 2 {
                let (slot, q) = groups.iter_mut().find(|(_, q)| !q.is_empty()).unwrap();
                if q.len() >= 2 {
                    let take_n = q.len().min(4);
                    let mut chunk = Vec::with_capacity(take_n);
                    for _ in 0..take_n {
                        let (tok, pos) = q.pop_front().unwrap();
                        chunk.push((*slot, tok, pos));
                    }
                    self.spec_buf[*slot].clear();
                    let ids = cluster.step_causal_chunk(&chunk).map_err(ax_err)?;
                    if let Some(&last_id) = ids.last() {
                        set_pred(&mut preds, *slot, last_id);
                    }
                    continue;
                }
            }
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
            if allow_spec
                && self.mtp
                && !more_after
                && active.len() == 1
                && active[0].2 > 0
                && active[0].2 + 8 < self.max_seq
                && self.spec_buf[active[0].0].is_empty()
            {
                let (slot, tok, pos) = active[0];
                let (emitted, _, _) = cluster.step_spec_decode(slot, tok, pos).map_err(ax_err)?;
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
                let ids = cluster.step_batch(&to_run).map_err(ax_err)?;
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

/// Enforces `allowed` token masks on host-returned greedy picks.
pub(crate) fn apply_allowed(ids: &mut [u32], allowed: &[Allowed]) {
    for (id, allow) in ids.iter_mut().zip(allowed) {
        if allow.allows(*id) {
            continue;
        }
        match allow {
            Allowed::One(tok) => *id = *tok,
            Allowed::Few(list) if !list.is_empty() => *id = list[0],
            Allowed::Bits(bits) => {
                for (w, &word) in bits.iter().enumerate() {
                    if word != 0 {
                        *id = w as u32 * 32 + word.trailing_zeros();
                        break;
                    }
                }
            }
            Allowed::Any | Allowed::Few(_) | Allowed::Except(_) => {}
        }
    }
}

impl Hooks for AxEngine {
    fn context(&self) -> usize {
        self.max_seq
    }
    fn slots(&self) -> usize {
        self.max_batch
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
        self.runner.as_ref()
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
        rows: &[Row],
        allowed: &[Allowed],
        _edits: &[&[Edit]],
    ) -> Result<Vec<u32>, Error> {
        let mut ids = self.step_rows(rows, true)?;
        apply_allowed(&mut ids, allowed);
        Ok(ids)
    }
    fn guided(
        &mut self,
        rows: &[Row],
        allowed: &[Allowed],
        _sparse: bool,
    ) -> Result<Vec<u32>, Error> {
        let mut ids = self.step_rows(rows, true)?;
        apply_allowed(&mut ids, allowed);
        Ok(ids)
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
        asked
            .unwrap_or_else(|| {
                if self.prefill_chunk_rows > 0 {
                    self.prefill_chunk_rows
                } else {
                    self.max_batch.saturating_mul(128)
                }
            })
            .max(1)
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
        self.max_batch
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
        if let Ok(mut guard) = self.cluster.lock()
            && let Some(cluster) = guard.as_mut()
        {
            let _ = cluster.reset_slot(s);
        }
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
