//! Native MXFP8 and 4-chip resident C2C doorbell.

#[cfg(feature = "ax8860")]
use crate::c2c::{
    C2cMap, NLSM_PHYS_BASE, NLSM_USER_FIRST, RankInfo, bind_module, collect_symbols,
    map_remote_phy, to_beats,
};
#[cfg(feature = "ax8860")]
use std::collections::HashMap;
#[cfg(feature = "ax8860")]
use std::fs;
#[cfg(feature = "ax8860")]
use std::path::{Path, PathBuf};
#[cfg(feature = "ax8860")]
use std::time::Instant;
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::doorbell::Device;
use tessera_ax8860::qwen4::doorbell::parse_resident;
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::doorbell::{CmmBuf, encode_addr, write_table_uncached};
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::doorbell::{Context, Kernel, RemoteMap, SignalBlock};
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::math::dsb_sy;

#[cfg(feature = "ax8860")]
use super::doorbell::{DS41_B1_BATCH, DS41_B4_BATCH, DS41_B8_BATCH};
#[cfg(feature = "ax8860")]
use super::mtp::{
    OFF_SLICE_DN_S, OFF_SLICE_DN_W, OFF_SLICE_GU_S, OFF_SLICE_GU_W, SPLIT_SLICE_BYTES,
    SplitSliceJob,
};
#[cfg(feature = "ax8860")]
use super::turbo_proto::{PhyProj, host_barrier};
#[cfg(feature = "ax8860")]
use crate::axcl_rt::DeviceWorkerChannel;

/// Optional chained next-layer addresses for Doorbell B.
#[cfg(feature = "ax8860")]
pub(crate) type NextLayerChain<'a> = (&'a [u64; 12], &'a [u64; 17], Option<&'a [u64; 4]>);

/// Returns `(exp_lo, exp_hi)` TP=4 slice counts for a batch tier.
pub fn tier_exp_slices(batch: usize) -> (usize, usize) {
    match batch {
        1 => (32, 36),
        4 => (64, 128),
        _ => (64, 128),
    }
}

/// Command descriptor for `ds41_turbo` / `ds41_turbo_c2c` resident blocks.
#[derive(Clone, Debug)]
pub(crate) struct TurboCmdLayout {
    pub(crate) select: Vec<usize>,
    pub(crate) table: usize,
    pub(crate) remote_chips: Vec<u8>,
}

#[derive(Clone, Debug)]
pub(crate) struct TurboCmdSet {
    pub(crate) words: usize,
    pub(crate) attn: TurboCmdLayout,
    pub(crate) attn_rows: TurboCmdLayout,
    pub(crate) attn_out: TurboCmdLayout,
    pub(crate) experts_lo: TurboCmdLayout,
    pub(crate) experts_hi: TurboCmdLayout,
    pub(crate) hyper_step: TurboCmdLayout,
    pub(crate) gate_proj: TurboCmdLayout,
    pub(crate) attn_in: TurboCmdLayout,
    pub(crate) idx_q: TurboCmdLayout,
    pub(crate) wkv: TurboCmdLayout,
    pub(crate) engram_wkv: TurboCmdLayout,
    pub(crate) mtp_main: TurboCmdLayout,
    pub(crate) markov_tp4: TurboCmdLayout,
    pub(crate) lm_head_tp4: TurboCmdLayout,
}

impl TurboCmdSet {
    pub(crate) fn from_source(src: &str, defs: &[&str]) -> Result<Self, String> {
        let parsed = parse_resident(src)?;
        let cmds = parsed.commands(defs)?;
        let find = |name: &str| -> Option<TurboCmdLayout> {
            cmds.commands
                .iter()
                .find(|c| c.name == name)
                .map(|c| TurboCmdLayout {
                    select: c.select.iter().map(|&w| w as usize).collect(),
                    table: c.table as usize,
                    remote_chips: c.remote.iter().map(|r| r.chip).collect(),
                })
        };
        let req = |name: &str| -> Result<TurboCmdLayout, String> {
            find(name).ok_or_else(|| format!("missing turbo command `{name}`"))
        };
        Ok(Self {
            words: cmds.words as usize,
            attn: req("attn")?,
            attn_rows: req("attn_rows")?,
            attn_out: req("attn_out")?,
            experts_lo: req("experts_lo")?,
            experts_hi: req("experts_hi")?,
            hyper_step: req("hyper_step")?,
            gate_proj: req("gate_proj")?,
            attn_in: req("attn_in")?,
            idx_q: req("idx_q")?,
            wkv: req("wkv")?,
            engram_wkv: req("engram_wkv")?,
            mtp_main: req("mtp_main")?,
            markov_tp4: req("markov_tp4")?,
            lm_head_tp4: req("lm_head_tp4")?,
        })
    }
}

/// Compiles `ds41_turbo.kernel` (non-C2C) to raw `.neu` bytes.
pub fn compile_turbo_neu(defs: &[&str]) -> Result<Vec<u8>, String> {
    tessera_ax8860::qwen4::doorbell::compile_neu(tessera_ax8860_kernels::DS41_TURBO, defs)
}

#[cfg(feature = "ax8860")]
struct TurboBatchSlot {
    batch: usize,
    exp_lo: usize,
    exp_hi: usize,
    kernel: Kernel,
    cmd: CmmBuf,
    sh: CmmBuf,
    done: CmmBuf,
    moe_scales: CmmBuf,
    moe_factors: CmmBuf,
    moe_table: CmmBuf,
    cmds: TurboCmdSet,
}

/// Resident doorbell supporting native MXFP8 + optional 4-chip resident NeuLink C2C.
#[cfg(feature = "ax8860")]
pub(crate) struct TurboDoorbell {
    ctx: Context,
    unused: CmmBuf,
    slots: Vec<TurboBatchSlot>,
    active_idx: usize,
    pub(crate) cmds: TurboCmdSet,
    pub(crate) remote_out_phy: [u64; 8],
    pub(crate) is_c2c: bool,
    active_batch: usize,
    active_words: usize,
    seq: i32,
    stopped: bool,
    _signals: Option<SignalBlock>,
    sig_start: u32,
    sig_count: u32,
    _remotes: Vec<RemoteMap>,
}

#[cfg(feature = "ax8860")]
impl TurboDoorbell {
    /// Starts plain (non-C2C) MXFP8+NVFP4 resident doorbell (`host-inproc` mode).
    pub(crate) fn start_plain(
        ctx: &Context,
        cache_dir: Option<PathBuf>,
        max_batch: usize,
        mtp: bool,
    ) -> Result<Self, String> {
        if let Some(ref d) = cache_dir {
            let _ = fs::create_dir_all(d);
        }
        let batches = batch_tiers(max_batch, mtp);
        let mut slots = Vec::with_capacity(batches.len());
        for &b in &batches {
            let (elo, ehi) = tier_exp_slices(b);
            let pb = format!("batch={b}");
            let s_lo = format!("exp_lo={elo}");
            let s_hi = format!("exp_hi={ehi}");
            let defs = [
                "n_cores=4",
                pb.as_str(),
                s_lo.as_str(),
                s_hi.as_str(),
                "compressed=0",
            ];
            let cmds = TurboCmdSet::from_source(tessera_ax8860_kernels::DS41_TURBO, &defs)?;
            let tag = format!("ds41_turbo_b{b}_sp_{elo}_{ehi}_v05");
            let kernel = load_plain_kernel(ctx, cache_dir.as_ref(), &tag, &defs)?;
            slots.push(alloc_slot(ctx, b, elo, ehi, kernel, cmds)?);
        }
        Self::finish_init(ctx, slots, [0; 8], false, None, 0, 0, Vec::new())
    }

    /// Starts 4-chip resident C2C doorbell bound to `out_phy`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_c2c<F>(
        ctx: &Context,
        rank: usize,
        world: usize,
        channels: u8,
        max_batch: usize,
        mtp: bool,
        out_phy: u64,
        out_bytes: usize,
        require_1hop: bool,
        exchange: F,
    ) -> Result<Self, String>
    where
        F: FnOnce(RankInfo) -> Result<Vec<RankInfo>, String>,
    {
        if world != 4 {
            return Err(format!("ds41_turbo_c2c requires world=4, got {world}"));
        }
        let ch = channels.clamp(1, 2);
        let parsed = parse_resident(tessera_ax8860_kernels::DS41_TURBO_C2C)?;
        let batches = batch_tiers(max_batch, mtp);
        let mut compiled = Vec::with_capacity(batches.len());
        for &b in &batches {
            let (elo, ehi) = tier_exp_slices(b);
            let pb = format!("batch={b}");
            let s_lo = format!("exp_lo={elo}");
            let s_hi = format!("exp_hi={ehi}");
            let rk = format!("rank={rank}");
            let ch_s = format!("channels={ch}");
            let defs = [
                "n_cores=4",
                pb.as_str(),
                s_lo.as_str(),
                s_hi.as_str(),
                "rounds=2",
                rk.as_str(),
                ch_s.as_str(),
                "compressed=0",
            ];
            let cmds = TurboCmdSet::from_source(tessera_ax8860_kernels::DS41_TURBO_C2C, &defs)?;
            let module = parsed.module(&defs)?;
            compiled.push((b, elo, ehi, cmds, module));
        }
        let (_syms0, _bufs0, sig_names) = collect_symbols(&compiled[0].4);
        let sig_count = sig_names.len().max(1) as u32;
        let min_sig = NLSM_USER_FIRST;
        let (signals, sig_start, sig_phy) = match ctx.alloc_signals(sig_count) {
            Ok(blk) if blk.start_id() >= min_sig => {
                let _ = blk.clear();
                let (st, ph) = (blk.start_id(), blk.phy());
                (Some(blk), st, ph)
            }
            Ok(blk) => {
                drop(blk);
                let _ = ctx.clear_signals(min_sig, sig_count);
                (None, min_sig, NLSM_PHYS_BASE + u64::from(min_sig) * 4)
            }
            Err(_) => {
                let _ = ctx.clear_signals(min_sig, sig_count);
                (None, min_sig, NLSM_PHYS_BASE + u64::from(min_sig) * 4)
            }
        };
        let map = C2cMap::from_dir(Path::new("/proc/ax_proc/c2c_map"));
        let local_chip_id = map.local_chip_id.unwrap_or(rank as u32);
        let local_ep = RankInfo {
            rank: rank as u8,
            chip_id: local_chip_id,
            buf0_phy: out_phy,
            buf1_phy: 0,
            sig_phy,
        };
        let ranks = exchange(local_ep)?;
        let mut remotes = Vec::new();
        let mut remote_out_phy = [0u64; 8];
        let mut peer_sig_bases: HashMap<u8, u64> = HashMap::new();
        remote_out_phy[rank] = out_phy;

        for ep in &ranks {
            if ep.rank as usize == rank {
                continue;
            }
            let mapped_out = map_remote_phy(
                ctx,
                ep.chip_id,
                ep.buf0_phy,
                out_bytes as u64,
                false,
                &mut remotes,
            )?;
            if let Err(e) = map.check_1hop(mapped_out)
                && require_1hop
            {
                return Err(format!("1-hop out@{} check: {e}", ep.rank));
            }
            remote_out_phy[ep.rank as usize] = mapped_out;
            let mapped_sig = map_remote_phy(ctx, ep.chip_id, ep.sig_phy, 4096, true, &mut remotes)?;
            if let Err(e) = map.check_1hop(mapped_sig)
                && require_1hop
            {
                return Err(format!("1-hop sig@{} check: {e}", ep.rank));
            }
            peer_sig_bases.insert(ep.rank, mapped_sig);
        }

        let mut slots = Vec::with_capacity(compiled.len());
        for (b, elo, ehi, cmds, module) in compiled {
            let z = |sz: usize| -> Result<CmmBuf, String> {
                let mut buf = CmmBuf::alloc_uncached(ctx, sz)?;
                buf.as_mut_slice().fill(0);
                Ok(buf)
            };
            let words = cmds.words;
            let cmd_buf = z(words * 4)?;
            let sh_buf = z(words * 4)?;
            let done_buf = z(4 * words * 4)?;
            let moe_scales = CmmBuf::alloc_cached(ctx, (ehi * 16 * 4).next_multiple_of(64))?;
            let moe_factors = CmmBuf::alloc_cached(ctx, (ehi * b * 8 * 4).next_multiple_of(64))?;
            let moe_table = z((8 + 4 * ehi) * 8 + 64)?;

            let (syms, _bufs, s_names) = collect_symbols(&module);
            let mut table = HashMap::new();
            for sym in &syms {
                if sym.name == "shared" && sym.chip as usize == rank {
                    table.insert(sym.clone(), to_beats(sh_buf.phy, "shared")?);
                    continue;
                }
                let sidx = s_names.iter().position(|n| n == &sym.name).ok_or_else(|| {
                    format!(
                        "unexpected non-signal link symbol {}@{}",
                        sym.name, sym.chip
                    )
                })?;
                let val = if sym.chip as usize == rank {
                    u64::from(sig_start + sidx as u32)
                } else {
                    let base = *peer_sig_bases
                        .get(&sym.chip)
                        .ok_or_else(|| format!("missing peer sig base for rank {}", sym.chip))?;
                    base + (sidx as u64) * 4
                };
                table.insert(sym.clone(), val);
            }
            let bound = bind_module(&module, &table)?;
            let kernel = ctx
                .load_module(&bound)
                .map_err(|e| format!("load ds41_turbo_c2c B={b}: {e}"))?;
            slots.push(TurboBatchSlot {
                batch: b,
                exp_lo: elo,
                exp_hi: ehi,
                kernel,
                cmd: cmd_buf,
                sh: sh_buf,
                done: done_buf,
                moe_scales,
                moe_factors,
                moe_table,
                cmds,
            });
        }
        Self::finish_init(
            ctx,
            slots,
            remote_out_phy,
            true,
            signals,
            sig_start,
            sig_count,
            remotes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_init(
        ctx: &Context,
        slots: Vec<TurboBatchSlot>,
        remote_out_phy: [u64; 8],
        is_c2c: bool,
        signals: Option<SignalBlock>,
        sig_start: u32,
        sig_count: u32,
        remotes: Vec<RemoteMap>,
    ) -> Result<Self, String> {
        let mut unused = CmmBuf::alloc_uncached(ctx, 32)?;
        unused.as_mut_slice().fill(0);
        dsb_sy();
        let init_idx = if slots.iter().any(|s| s.batch == 6) {
            0
        } else {
            slots.len() - 1
        };
        let init_batch = slots[init_idx].batch;
        ctx.set_wait_tuning(200, 10_000);
        ctx.enqueue(
            &slots[init_idx].kernel,
            &[unused.vir],
            &[
                slots[init_idx].cmd.vir,
                slots[init_idx].sh.vir,
                slots[init_idx].done.vir,
            ],
        )
        .map_err(|e| format!("enqueue turbo B={init_batch}: {e}"))?;
        let cmds = slots[init_idx].cmds.clone();
        let active_words = cmds.words;
        Ok(Self {
            ctx: ctx.clone(),
            unused,
            slots,
            active_idx: init_idx,
            cmds,
            remote_out_phy,
            is_c2c,
            active_batch: init_batch,
            active_words,
            seq: 0,
            stopped: false,
            _signals: signals,
            sig_start,
            sig_count,
            _remotes: remotes,
        })
    }

    pub(crate) fn active_exp_limits(&self) -> (usize, usize) {
        let sl = &self.slots[self.active_idx];
        (sl.exp_lo, sl.exp_hi)
    }

    pub(crate) fn switch_batch(
        &mut self,
        batch: usize,
        ch: &DeviceWorkerChannel,
    ) -> Result<(), String> {
        let idx = self
            .slots
            .iter()
            .position(|s| s.batch == batch)
            .ok_or_else(|| format!("turbo doorbell batch {batch} not loaded"))?;
        if self.active_idx == idx && !self.stopped {
            return Ok(());
        }
        self.stop_clean()?;
        if self.is_c2c {
            host_barrier(ch)?;
            if self.sig_count > 0 {
                let _ = self.ctx.clear_signals(self.sig_start, self.sig_count);
            }
            host_barrier(ch)?;
        }
        let sl = &mut self.slots[idx];
        sl.cmd.as_mut_slice().fill(0);
        sl.sh.as_mut_slice().fill(0);
        sl.done.as_mut_slice().fill(0);
        dsb_sy();
        self.ctx
            .enqueue(
                &sl.kernel,
                &[self.unused.vir],
                &[sl.cmd.vir, sl.sh.vir, sl.done.vir],
            )
            .map_err(|e| format!("enqueue turbo B={batch}: {e}"))?;
        self.active_idx = idx;
        self.active_batch = batch;
        self.active_words = sl.cmds.words;
        self.cmds = sl.cmds.clone();
        self.seq = 0;
        self.stopped = false;
        Ok(())
    }

    /// Writes up to six tables and launches one doorbell.
    pub(crate) fn exec_chain(
        &mut self,
        tbl: &mut CmmBuf,
        ops: &[(&TurboCmdLayout, &[u64])],
    ) -> Result<(), String> {
        self.exec_chain_ext(tbl, ops, &[], &[])
    }

    fn exec_chain_ext(
        &mut self,
        tbl: &mut CmmBuf,
        ops: &[(&TurboCmdLayout, &[u64])],
        extra_flags: &[(usize, i32)],
        extra_tables: &[(usize, u64)],
    ) -> Result<(), String> {
        let words = unsafe { std::slice::from_raw_parts_mut(tbl.vir as *mut i32, tbl.size / 4) };
        let mut fl = [(0usize, 0i32); 32];
        let mut nf = 0usize;
        let mut tbls = [(0usize, 0u64); 8];
        let mut nt = 0usize;
        for &ef in extra_flags {
            fl[nf] = ef;
            nf += 1;
        }
        for &et in extra_tables {
            tbls[nt] = et;
            nt += 1;
        }
        let mut off_bytes = 0usize;
        for (cmd, addrs) in ops {
            let base_i32 = off_bytes / 4;
            for (i, &phy) in addrs.iter().enumerate() {
                let [lo, hi] = encode_addr(phy);
                unsafe {
                    core::ptr::write_volatile(&mut words[base_i32 + 2 * i], lo);
                    core::ptr::write_volatile(&mut words[base_i32 + 2 * i + 1], hi);
                }
            }
            tbls[nt] = (cmd.table, tbl.phy + off_bytes as u64);
            nt += 1;
            off_bytes += (addrs.len() * 8).next_multiple_of(64);
            for &w in &cmd.select {
                if !fl[..nf].iter().any(|&(ew, _)| ew == w) {
                    fl[nf] = (w, 1);
                    nf += 1;
                }
            }
        }
        dsb_sy();
        self.exec_raw(&fl[..nf], &tbls[..nt])
    }

    /// Chains `[hyper_step + attn_in + optional idx_q]` (layer 0 & post-Engram).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_hyper_attn_in(
        &mut self,
        tbl: &mut CmmBuf,
        hyper_addrs: &[u64; 12],
        attn_in_addrs: &[u64; 17],
        idx_q: Option<&[u64; 4]>,
    ) -> Result<(), String> {
        let (c_hy, c_ai, c_iq) = (
            self.cmds.hyper_step.clone(),
            self.cmds.attn_in.clone(),
            self.cmds.idx_q.clone(),
        );
        if let Some(iq) = idx_q {
            self.exec_chain(
                tbl,
                &[(&c_hy, hyper_addrs), (&c_ai, attn_in_addrs), (&c_iq, iq)],
            )
        } else {
            self.exec_chain(tbl, &[(&c_hy, hyper_addrs), (&c_ai, attn_in_addrs)])
        }
    }

    /// Runs standalone `hyper_step` (before Engram on layers 1 & 14).
    pub(crate) fn exec_hyper_step(
        &mut self,
        tbl: &mut CmmBuf,
        hyper_addrs: &[u64; 12],
    ) -> Result<(), String> {
        let c_hy = self.cmds.hyper_step.clone();
        self.exec_chain(tbl, &[(&c_hy, hyper_addrs)])
    }

    /// Runs standalone `selected_attention` for one slot.
    pub(crate) fn exec_attn(
        &mut self,
        tbl: &mut CmmBuf,
        attn_addrs: &[u64; 11],
    ) -> Result<(), String> {
        let c_at = self.cmds.attn.clone();
        self.exec_chain(tbl, &[(&c_at, attn_addrs)])
    }

    /// Doorbell A: chains attention, output projection, hyper, and gate.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_doorbell_a(
        &mut self,
        tbl: &mut CmmBuf,
        attn_addrs: Option<&[u64; 11]>,
        out_base_addrs: &[u64; 10],
        ffn_hyper_gate: Option<(&[u64; 12], &[u64; 5])>,
    ) -> Result<(), String> {
        let (c_at, c_ao, c_hy, c_gt) = (
            self.cmds.attn.clone(),
            self.cmds.attn_out.clone(),
            self.cmds.hyper_step.clone(),
            self.cmds.gate_proj.clone(),
        );
        let mut ao = [0u64; 18];
        ao[..10].copy_from_slice(out_base_addrs);
        let mut na = 10usize;
        if self.is_c2c {
            for &rc in &c_ao.remote_chips {
                ao[na] = self.remote_out_phy[rc as usize];
                na += 1;
            }
        }
        let mut ops: Vec<(&TurboCmdLayout, &[u64])> = Vec::with_capacity(4);
        if let Some(a) = attn_addrs {
            ops.push((&c_at, a));
        }
        ops.push((&c_ao, &ao[..na]));
        if let Some((hy, gt)) = ffn_hyper_gate {
            ops.push((&c_hy, hy));
            ops.push((&c_gt, gt));
        }
        self.exec_chain(tbl, &ops)
    }

    /// Chains `[hyper_step + gate_proj]` (used in `host-inproc` mode after host AR).
    pub(crate) fn exec_hyper_and_gate(
        &mut self,
        tbl: &mut CmmBuf,
        hyper_addrs: &[u64; 12],
        gate_addrs: &[u64; 5],
    ) -> Result<(), String> {
        let (c_hy, c_gt) = (self.cmds.hyper_step.clone(), self.cmds.gate_proj.clone());
        self.exec_chain(tbl, &[(&c_hy, hyper_addrs), (&c_gt, gate_addrs)])
    }

    /// Chains `[hyper_step (final_norm) + lm_head_tp4 chunk 0]`.
    pub(crate) fn exec_hyper_and_lm(
        &mut self,
        tbl: &mut CmmBuf,
        hyper_addrs: &[u64; 12],
        lm_addrs: &[u64; 5],
    ) -> Result<(), String> {
        let (c_hy, c_lm) = (self.cmds.hyper_step.clone(), self.cmds.lm_head_tp4.clone());
        self.exec_chain(tbl, &[(&c_hy, hyper_addrs), (&c_lm, lm_addrs)])
    }

    /// Doorbell A with batched `attn_rows` for multi-row blocks.
    pub(crate) fn exec_doorbell_a_rows(
        &mut self,
        tbl: &mut CmmBuf,
        attn_addrs: &[u64; 11],
        out_base_addrs: &[u64; 10],
        ffn_hyper_gate: Option<(&[u64; 12], &[u64; 5])>,
    ) -> Result<(), String> {
        let (c_at, c_ao, c_hy, c_gt) = (
            self.cmds.attn_rows.clone(),
            self.cmds.attn_out.clone(),
            self.cmds.hyper_step.clone(),
            self.cmds.gate_proj.clone(),
        );
        let mut ao = [0u64; 18];
        ao[..10].copy_from_slice(out_base_addrs);
        let mut na = 10usize;
        if self.is_c2c {
            for &rc in &c_ao.remote_chips {
                ao[na] = self.remote_out_phy[rc as usize];
                na += 1;
            }
        }
        if let Some((hy, gt)) = ffn_hyper_gate {
            self.exec_chain(
                tbl,
                &[
                    (&c_at, attn_addrs),
                    (&c_ao, &ao[..na]),
                    (&c_hy, hy),
                    (&c_gt, gt),
                ],
            )
        } else {
            self.exec_chain(tbl, &[(&c_at, attn_addrs), (&c_ao, &ao[..na])])
        }
    }

    pub(crate) fn exec_mxfp8(
        &mut self,
        tbl: &mut CmmBuf,
        cmd_idx: u8,
        in_phy: u64,
        p: PhyProj,
        out_phy: u64,
    ) -> Result<(), String> {
        write_table_uncached(tbl, &[in_phy, p.w, p.s, out_phy]);
        let cmd = match cmd_idx {
            2 => self.cmds.wkv.clone(),
            7 => self.cmds.mtp_main.clone(),
            8 => self.cmds.markov_tp4.clone(),
            _ => self.cmds.engram_wkv.clone(),
        };
        self.exec_one(&cmd, tbl.phy, &[])
    }

    pub(crate) fn exec_nvfp4(
        &mut self,
        tbl: &mut CmmBuf,
        in_phy: u64,
        p: PhyProj,
        out_phy: u64,
    ) -> Result<(), String> {
        write_table_uncached(tbl, &[in_phy, p.w, p.s, p.f, out_phy]);
        let cmd = self.cmds.lm_head_tp4.clone();
        self.exec_one(&cmd, tbl.phy, &[])
    }

    /// Doorbell B: chains `split_experts_nvfp4` with next-layer preamble.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_split_experts(
        &mut self,
        tbl: &mut CmmBuf,
        exp_base_phy: u64,
        b_exec: usize,
        hid_phy: u64,
        out_phy: u64,
        core_sums_phy: u64,
        max_chip_slices: usize,
        jobs: &[SplitSliceJob],
        chain_next: Option<NextLayerChain<'_>>,
    ) -> Result<(), String> {
        let (exp_lo, exp_hi) = self.active_exp_limits();
        let use_hi = max_chip_slices > exp_lo;
        let cmd_slices = if use_hi { exp_hi } else { exp_lo };
        let exp_cmd = if use_hi {
            self.cmds.experts_hi.clone()
        } else {
            self.cmds.experts_lo.clone()
        };
        let remote_out = self.remote_out_phy;
        let is_c2c = self.is_c2c;
        let tbl_phy = {
            let sl = &mut self.slots[self.active_idx];
            assert!(cmd_slices * 16 * 4 <= sl.moe_scales.size);
            assert!(cmd_slices * b_exec * 8 * 4 <= sl.moe_factors.size);
            let sc = unsafe {
                std::slice::from_raw_parts_mut(sl.moe_scales.vir as *mut f32, cmd_slices * 16)
            };
            let fac = unsafe {
                std::slice::from_raw_parts_mut(
                    sl.moe_factors.vir as *mut f32,
                    cmd_slices * b_exec * 8,
                )
            };
            let tw = unsafe {
                std::slice::from_raw_parts_mut(
                    sl.moe_table.vir as *mut i32,
                    (8 + 4 * cmd_slices) * 2,
                )
            };
            let mut put = |idx: usize, phy: u64| {
                let [lo, hi] = encode_addr(phy);
                unsafe {
                    core::ptr::write_volatile(&mut tw[2 * idx], lo);
                    core::ptr::write_volatile(&mut tw[2 * idx + 1], hi);
                }
            };
            put(0, hid_phy);
            put(1, sl.moe_scales.phy);
            put(2, sl.moe_factors.phy);
            for i in 0..cmd_slices {
                let (s_idx, sg, su, f_arr) = if i < jobs.len() {
                    (
                        jobs[i].slice_idx,
                        jobs[i].s_gate,
                        jobs[i].s_up,
                        jobs[i].factors,
                    )
                } else {
                    (0, 0.0, 0.0, [0.0; 8])
                };
                let s_phy = exp_base_phy + (s_idx as u64) * (SPLIT_SLICE_BYTES as u64);
                put(3 + 4 * i, s_phy + OFF_SLICE_GU_W as u64);
                put(3 + 4 * i + 1, s_phy + OFF_SLICE_GU_S as u64);
                put(3 + 4 * i + 2, s_phy + OFF_SLICE_DN_W as u64);
                put(3 + 4 * i + 3, s_phy + OFF_SLICE_DN_S as u64);
                sc[i * 16..i * 16 + 8].fill(sg);
                sc[i * 16 + 8..i * 16 + 16].fill(su);
                for (b, &fv) in f_arr.iter().enumerate().take(b_exec) {
                    let fb = (i * b_exec + b) * 8;
                    fac[fb..fb + 8].fill(fv);
                }
            }
            let tail = 3 + 4 * cmd_slices;
            put(tail, out_phy);
            put(tail + 1, core_sums_phy);
            if is_c2c {
                for (ri, &rc) in exp_cmd.remote_chips.iter().enumerate() {
                    put(tail + 2 + ri, remote_out[rc as usize]);
                }
            }
            sl.moe_scales.flush_fast(cmd_slices * 16 * 4)?;
            sl.moe_factors.flush_fast(cmd_slices * b_exec * 8 * 4)?;
            dsb_sy();
            sl.moe_table.phy
        };

        let mut fl = [(0usize, 0i32); 8];
        let mut nf = 0usize;
        for &w in &exp_cmd.select {
            fl[nf] = (w, 1);
            nf += 1;
        }
        let xtbls = [(exp_cmd.table, tbl_phy)];
        if let Some((hy, ai, iq_opt)) = chain_next {
            let (c_hy, c_ai, c_iq) = (
                self.cmds.hyper_step.clone(),
                self.cmds.attn_in.clone(),
                self.cmds.idx_q.clone(),
            );
            if let Some(iq) = iq_opt {
                self.exec_chain_ext(
                    tbl,
                    &[(&c_hy, hy), (&c_ai, ai), (&c_iq, iq)],
                    &fl[..nf],
                    &xtbls,
                )
            } else {
                self.exec_chain_ext(tbl, &[(&c_hy, hy), (&c_ai, ai)], &fl[..nf], &xtbls)
            }
        } else {
            self.exec_raw(&fl[..nf], &xtbls)
        }
    }

    pub(crate) fn exec_one(
        &mut self,
        cmd: &TurboCmdLayout,
        tbl_phy: u64,
        extra: &[(usize, i32)],
    ) -> Result<(), String> {
        let mut fl = [(0usize, 0i32); 32];
        let mut nf = 0usize;
        for &w in &cmd.select {
            fl[nf] = (w, 1);
            nf += 1;
        }
        for &ef in extra {
            fl[nf] = ef;
            nf += 1;
        }
        self.exec_raw(&fl[..nf], &[(cmd.table, tbl_phy)])
    }

    fn exec_raw(&mut self, flags: &[(usize, i32)], tables: &[(usize, u64)]) -> Result<(), String> {
        self.seq = self.seq.wrapping_add(1);
        if self.seq == 0 {
            self.seq = 1;
        }
        let (seq, words) = (self.seq, self.active_words);
        let sl = &self.slots[self.active_idx];
        let (cmd_p, done_p) = (sl.cmd.vir as *mut i32, sl.done.vir as *const i32);
        unsafe {
            for k in 1..words {
                core::ptr::write_volatile(cmd_p.add(k), 0);
            }
            core::ptr::write_volatile(cmd_p.add(1), 1);
            core::ptr::write_volatile(cmd_p.add(2), seq);
            for &(w_idx, val) in flags {
                core::ptr::write_volatile(cmd_p.add(w_idx), val);
            }
            for &(t_idx, phy) in tables {
                let [lo, hi] = encode_addr(phy);
                core::ptr::write_volatile(cmd_p.add(t_idx), lo);
                core::ptr::write_volatile(cmd_p.add(t_idx + 1), hi);
            }
            dsb_sy();
            core::ptr::write_volatile(cmd_p, 1);
            dsb_sy();
        }
        let t_wait = Instant::now();
        let mut spins = 0u32;
        loop {
            let (d0, d1, d2, d3) = unsafe {
                (
                    core::ptr::read_volatile(done_p.add(2)),
                    core::ptr::read_volatile(done_p.add(words + 2)),
                    core::ptr::read_volatile(done_p.add(2 * words + 2)),
                    core::ptr::read_volatile(done_p.add(3 * words + 2)),
                )
            };
            if d0 == seq && d1 == seq && d2 == seq && d3 == seq {
                break;
            }
            spins = spins.wrapping_add(1);
            if (spins & 0xffff) == 0 && t_wait.elapsed().as_secs() >= 10 {
                self.stopped = true;
                return Err(format!(
                    "turbo resident B={} timeout seq={seq} done=[{d0},{d1},{d2},{d3}]",
                    self.active_batch
                ));
            }
            core::hint::spin_loop();
        }
        Ok(())
    }

    pub(crate) fn stop_clean(&mut self) -> Result<(), String> {
        if self.stopped {
            return Ok(());
        }
        self.stopped = true;
        self.seq = self.seq.wrapping_add(1);
        if self.seq == 0 {
            self.seq = 1;
        }
        let (seq, words) = (self.seq, self.active_words);
        let sl = &self.slots[self.active_idx];
        let (cmd_p, done_p) = (sl.cmd.vir as *mut i32, sl.done.vir as *const i32);
        unsafe {
            for k in 1..words {
                core::ptr::write_volatile(cmd_p.add(k), 0);
            }
            core::ptr::write_volatile(cmd_p.add(1), 0);
            core::ptr::write_volatile(cmd_p.add(2), seq);
            dsb_sy();
            core::ptr::write_volatile(cmd_p, 1);
            dsb_sy();
        }
        let t0 = Instant::now();
        while t0.elapsed().as_secs() < 2 {
            let (d0, d1, d2, d3) = unsafe {
                (
                    core::ptr::read_volatile(done_p.add(2)),
                    core::ptr::read_volatile(done_p.add(words + 2)),
                    core::ptr::read_volatile(done_p.add(2 * words + 2)),
                    core::ptr::read_volatile(done_p.add(3 * words + 2)),
                )
            };
            if d0 == seq && d1 == seq && d2 == seq && d3 == seq {
                break;
            }
            core::hint::spin_loop();
        }
        self.ctx
            .finish()
            .map_err(|e| format!("turbo resident stop: {e}"))?;
        Ok(())
    }
}

#[cfg(feature = "ax8860")]
impl Drop for TurboDoorbell {
    fn drop(&mut self) {
        let _ = self.stop_clean();
    }
}

#[cfg(feature = "ax8860")]
fn batch_tiers(max_batch: usize, mtp: bool) -> Vec<usize> {
    let mut b = vec![DS41_B1_BATCH];
    if max_batch >= 2 {
        b.push(DS41_B4_BATCH);
    }
    if mtp {
        b.push(6);
    }
    if max_batch >= 7 || (!mtp && max_batch >= 5) {
        b.push(DS41_B8_BATCH);
    }
    b
}

#[cfg(feature = "ax8860")]
fn alloc_slot(
    ctx: &Context,
    batch: usize,
    exp_lo: usize,
    exp_hi: usize,
    kernel: Kernel,
    cmds: TurboCmdSet,
) -> Result<TurboBatchSlot, String> {
    let z = |sz: usize| -> Result<CmmBuf, String> {
        let mut b = CmmBuf::alloc_uncached(ctx, sz)?;
        b.as_mut_slice().fill(0);
        Ok(b)
    };
    let w = cmds.words;
    Ok(TurboBatchSlot {
        batch,
        exp_lo,
        exp_hi,
        kernel,
        cmd: z(w * 4)?,
        sh: z(w * 4)?,
        done: z(4 * w * 4)?,
        moe_scales: CmmBuf::alloc_cached(ctx, (exp_hi * 16 * 4).next_multiple_of(64))?,
        moe_factors: CmmBuf::alloc_cached(ctx, (exp_hi * batch * 8 * 4).next_multiple_of(64))?,
        moe_table: z((8 + 4 * exp_hi) * 8 + 64)?,
        cmds,
    })
}

#[cfg(feature = "ax8860")]
fn load_plain_kernel(
    ctx: &Context,
    cache_dir: Option<&PathBuf>,
    tag: &str,
    defs: &[&str],
) -> Result<Kernel, String> {
    let path = cache_dir.map(|d| d.join(format!("{tag}.neu")));
    let neu = match path {
        Some(ref p) if p.exists() => {
            fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))?
        }
        Some(ref p) => {
            let b = compile_turbo_neu(defs)?;
            let _ = fs::write(p, &b);
            b
        }
        None => compile_turbo_neu(defs)?,
    };
    ctx.load_neu(&neu)
        .map_err(|e| format!("load_neu({tag}): {e}"))
}
