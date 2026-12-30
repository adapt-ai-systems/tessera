//! Resident doorbell and command layout for GLM-5.3 NVFP4 (4-chip.

#[cfg(feature = "ax8860")]
use crate::c2c::{
    C2cMap, NLSM_PHYS_BASE, NLSM_USER_FIRST, RankInfo, bind_module, collect_symbols, to_beats,
};
#[cfg(all(feature = "ax8860", unix))]
use crate::c2c::{RemoteMap, SignalBlock, clear_signals};
use ax_tinyc::asm::ChipAddress;
#[cfg(feature = "ax8860")]
use std::collections::HashMap;
#[cfg(feature = "ax8860")]
use std::fs;
#[cfg(feature = "ax8860")]
use std::path::{Path, PathBuf};
#[cfg(feature = "ax8860")]
use std::time::Instant;
#[cfg(feature = "ax8860")]
use tessera_ax8860::Device;
#[cfg(feature = "ax8860")]
use tessera_ax8860::gpukit::{Context, Kernel};
use tessera_ax8860::qwen4::doorbell::{CmdLayout, compile_neu, parse_resident};
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::doorbell::{CmmBuf, encode_addr};
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::math::dsb_sy;

pub const GLM53_HIDDEN: usize = 6144;
pub const GLM53_Q_LATENT: usize = 2048;
pub(crate) const GLM53_KV_LATENT: usize = 512;
pub(crate) const GLM53_NOPE: usize = 192;
pub(crate) const GLM53_ROPE: usize = 64;
pub const GLM53_KV_A_RAW: usize = GLM53_KV_LATENT + GLM53_ROPE;
pub const GLM53_Q_A_KV_A_PAD: usize = 3072;
pub(crate) const GLM53_HEADS: usize = 64;
pub(crate) const GLM53_LOCAL_HEADS: usize = 16;
pub(crate) const GLM53_V_HEAD_DIM: usize = 256;
pub(crate) const GLM53_Q_HEAD_DIM: usize = GLM53_NOPE + GLM53_ROPE;
pub const GLM53_Q_TP4: usize = GLM53_LOCAL_HEADS * GLM53_Q_HEAD_DIM;
pub const GLM53_O_TP4_IN: usize = GLM53_LOCAL_HEADS * GLM53_V_HEAD_DIM;
pub(crate) const GLM53_DENSE_LAYERS: usize = 3;
pub(crate) const GLM53_TOTAL_LAYERS: usize = 78;
pub const GLM53_DENSE_INNER_RAW: usize = 3072;
pub const GLM53_DENSE_INNER_PAD: usize = 4096;
pub(crate) const GLM53_MOE_INNER: usize = 512;
pub(crate) const GLM53_EXPERTS: usize = 256;
pub(crate) const GLM53_TOPK: usize = 8;
pub(crate) const GLM53_IDX_HEADS: usize = 32;
pub(crate) const GLM53_IDX_DIM: usize = 128;
pub(crate) const GLM53_IDX_KEEP: usize = 2048;
pub(crate) const GLM53_VOCAB_RAW: usize = 154_880;
pub(crate) const GLM53_VOCAB_TP4_RAW: usize = 38_720;
pub const GLM53_VOCAB_CHUNK: usize = 9728;
pub const GLM53_VOCAB_CHUNKS: usize = 4;

pub(crate) const GLM53_B1_BATCH: usize = 1;
pub(crate) const GLM53_B1_EXPERTS: usize = 16;
pub(crate) const GLM53_B1_BLOCKS: usize = GLM53_B1_EXPERTS / 32;
pub(crate) const GLM53_B1_SLOTS: usize = 31 + 32 * GLM53_B1_BLOCKS;
pub(crate) const GLM53_B1_GROUPS: usize = 10 + GLM53_B1_BLOCKS;

/// Physical 4-chip MaixBlade 1-hop NeuLink ring order .
pub const MAIXBLADE_RING_DEVS: [i32; 4] = [0, 1, 3, 2];

/// Returns embedded GLM-5.3 resident kernel source (no C2C channels).
pub(crate) fn resident_source() -> &'static str {
    tessera_ax8860_kernels::GLM53_RESIDENT
}

/// Returns embedded GLM-5.3 resident kernel source with 4-chip NeuLink.
pub(crate) fn resident_c2c_source() -> &'static str {
    tessera_ax8860_kernels::GLM53_RESIDENT_C2C
}

/// Compiles embedded GLM-5.3 resident kernel into raw `.neu` bytes.
pub(crate) fn compile_glm53_neu(defs: &[&str]) -> Result<Vec<u8>, String> {
    compile_neu(resident_source(), defs)
}

/// Compiles embedded GLM-5.3 resident C2C kernel into an unbound `Module`.
pub(crate) fn compile_glm53_c2c_module(defs: &[&str]) -> Result<ax_tinyc::asm::Module, String> {
    let parsed = parse_resident(resident_c2c_source())?;
    parsed.module(defs)
}

#[derive(Clone, Debug)]
pub(crate) struct Glm53CmdSet {
    pub words: usize,
    pub(crate) q_a_kv_a: CmdLayout,
    pub(crate) q_b_tp4: CmdLayout,
    pub(crate) o_proj_tp4: CmdLayout,
    pub(crate) dense_mlp_tp4: CmdLayout,
    pub(crate) moe_experts_tp4: CmdLayout,
    pub(crate) lm_head_tp4: CmdLayout,
    pub(crate) all_reduce_hid: Option<CmdLayout>,
    pub(crate) all_reduce_remote: Vec<ChipAddress>,
}

impl Glm53CmdSet {
    pub fn from_defs(defs: &[&str]) -> Result<Self, String> {
        Self::from_source(resident_source(), defs)
    }

    pub fn from_c2c_defs(defs: &[&str]) -> Result<Self, String> {
        Self::from_source(resident_c2c_source(), defs)
    }

    fn from_source(src: &str, defs: &[&str]) -> Result<Self, String> {
        let parsed = parse_resident(src)?;
        let cmds = parsed.commands(defs)?;
        let find = |name: &str| -> Option<(CmdLayout, Vec<ChipAddress>)> {
            cmds.commands.iter().find(|c| c.name == name).map(|c| {
                (
                    CmdLayout {
                        select: c.select.iter().map(|&w| w as usize).collect(),
                        table: c.table as usize,
                        rows: c.rows as usize,
                        n_tensors: c.inputs.len() + c.outputs.len(),
                        flag_word: c.flags.first().map(|f| f.word as usize),
                        flag_count: c.flags.first().map_or(0, |f| f.count as usize),
                    },
                    c.remote.clone(),
                )
            })
        };
        let req = |name: &str| -> Result<CmdLayout, String> {
            find(name)
                .map(|(l, _)| l)
                .ok_or_else(|| format!("missing GLM-5.3 resident command `{name}`"))
        };
        let (all_reduce_hid, all_reduce_remote) = match find("all_reduce_hid") {
            Some((l, rem)) => (Some(l), rem),
            None => (None, Vec::new()),
        };
        Ok(Self {
            words: cmds.words as usize,
            q_a_kv_a: req("q_a_kv_a")?,
            q_b_tp4: req("q_b_tp4")?,
            o_proj_tp4: req("o_proj_tp4")?,
            dense_mlp_tp4: req("dense_mlp_tp4")?,
            moe_experts_tp4: req("moe_experts_tp4")?,
            lm_head_tp4: req("lm_head_tp4")?,
            all_reduce_hid,
            all_reduce_remote,
        })
    }

    pub fn verify_layout(&self, slots: usize, groups: usize) -> Result<(), String> {
        let chk = |ok: bool, msg: &str| ok.then_some(()).ok_or_else(|| msg.to_string());
        for (name, c) in [
            ("q_a_kv_a", &self.q_a_kv_a),
            ("q_b_tp4", &self.q_b_tp4),
            ("o_proj_tp4", &self.o_proj_tp4),
            ("lm_head_tp4", &self.lm_head_tp4),
        ] {
            chk(c.n_tensors == 5, &format!("{name} tensor count"))?;
        }
        chk(
            self.dense_mlp_tp4.n_tensors == 9,
            "dense_mlp_tp4 tensor count",
        )?;
        chk(
            self.moe_experts_tp4.n_tensors == 4 + 4 * slots,
            "moe_experts_tp4 tensor count",
        )?;
        chk(
            self.moe_experts_tp4.flag_count == groups,
            "moe_experts_tp4 flag count",
        )?;
        if let Some(ar) = &self.all_reduce_hid {
            chk(ar.n_tensors == 1, "all_reduce_hid tensor count")?;
            chk(
                !self.all_reduce_remote.is_empty(),
                "all_reduce_hid remote list",
            )?;
        }
        Ok(())
    }
}

/// Callback that exchanges 4-chip C2C `RankInfo` endpoints.
#[cfg(feature = "ax8860")]
pub type C2cExchangeFn<'a> = Box<dyn FnOnce(RankInfo) -> Result<Vec<RankInfo>, String> + 'a>;

/// Callback-driven 4-chip resident NeuLink C2C setup.
#[cfg(feature = "ax8860")]
pub(crate) struct ResidentC2cSetup<'a> {
    pub rank: u8,
    pub buf_out_hid_phy: u64,
    pub buf_out_hid_bytes: usize,
    pub exchange: C2cExchangeFn<'a>,
}

/// Persistent resident doorbell runner for GLM-5.3 on AX8860P.
#[cfg(feature = "ax8860")]
pub(crate) struct Glm53Doorbell {
    ctx: Context,
    kernel_b1: Kernel,
    unused: CmmBuf,
    cmd_b1: CmmBuf,
    sh_b1: CmmBuf,
    done_b1: CmmBuf,
    pub(crate) moe_scales_b1: CmmBuf,
    pub(crate) moe_table_b1: CmmBuf,
    ar_table_b1: Option<CmmBuf>,
    _signals: Option<SignalBlock>,
    _remotes: Vec<RemoteMap>,
    pub(crate) cmds: Glm53CmdSet,
    seq: i32,
    stopped: bool,
}

#[cfg(feature = "ax8860")]
impl Glm53Doorbell {
    pub fn start_with_c2c(
        ctx: &Context,
        cache_dir: Option<PathBuf>,
        c2c: Option<ResidentC2cSetup<'_>>,
    ) -> Result<Self, String> {
        let Some(setup) = c2c else {
            let defs_b1 = ["n_cores=4", "batch=1", "experts=16", "compressed=0"];
            let cmds = Glm53CmdSet::from_defs(&defs_b1)?;
            cmds.verify_layout(GLM53_B1_SLOTS, GLM53_B1_GROUPS)?;
            let neu_b1 = match cache_dir.as_ref().map(|d| d.join("glm53_b1_v2.neu")) {
                Some(p) if p.is_file() => {
                    fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?
                }
                Some(p) => {
                    let b = compile_glm53_neu(&defs_b1)?;
                    if let Some(dir) = p.parent() {
                        let _ = fs::create_dir_all(dir);
                    }
                    let _ = fs::write(&p, &b);
                    b
                }
                None => compile_glm53_neu(&defs_b1)?,
            };
            let kernel_b1 = ctx
                .load_neu(&neu_b1)
                .map_err(|e| format!("load GLM53 B=1 kernel: {e}"))?;

            let unused = CmmBuf::alloc_uncached(ctx, 64)?;
            let cmd_b1 = CmmBuf::alloc_uncached(ctx, cmds.words * 4)?;
            let sh_b1 = CmmBuf::alloc_uncached(ctx, cmds.words * 4)?;
            let done_b1 = CmmBuf::alloc_uncached(ctx, 4 * cmds.words * 4)?;
            let moe_scales_b1 =
                CmmBuf::alloc_uncached(ctx, GLM53_B1_SLOTS * (1 + GLM53_B1_BATCH) * 32)?;
            let moe_table_b1 = CmmBuf::alloc_uncached(ctx, (4 + 4 * GLM53_B1_SLOTS) * 8)?;

            let mut db = Self {
                ctx: ctx.clone(),
                kernel_b1,
                unused,
                cmd_b1,
                sh_b1,
                done_b1,
                moe_scales_b1,
                moe_table_b1,
                ar_table_b1: None,
                _signals: None,
                _remotes: Vec::new(),
                cmds,
                seq: 0,
                stopped: true,
            };
            db.launch()?;
            return Ok(db);
        };

        let rank_def = format!("rank={}", setup.rank);
        let defs = [
            "n_cores=4",
            "batch=1",
            "experts=16",
            "rounds=2",
            rank_def.as_str(),
            "channels=2",
            "compressed=0",
        ];
        let cmds = Glm53CmdSet::from_c2c_defs(&defs)?;
        cmds.verify_layout(GLM53_B1_SLOTS, GLM53_B1_GROUPS)?;
        let module = compile_glm53_c2c_module(&defs)?;

        let unused = CmmBuf::alloc_uncached(ctx, 64)?;
        let cmd_b1 = CmmBuf::alloc_uncached(ctx, cmds.words * 4)?;
        let sh_b1 = CmmBuf::alloc_uncached(ctx, cmds.words * 4)?;
        let done_b1 = CmmBuf::alloc_uncached(ctx, 4 * cmds.words * 4)?;
        let moe_scales_b1 =
            CmmBuf::alloc_uncached(ctx, GLM53_B1_SLOTS * (1 + GLM53_B1_BATCH) * 32)?;
        let moe_table_b1 = CmmBuf::alloc_uncached(ctx, (4 + 4 * GLM53_B1_SLOTS) * 8)?;
        let ar_rows = (1 + cmds.all_reduce_remote.len()).next_multiple_of(4);
        let ar_table_b1 = CmmBuf::alloc_uncached(ctx, ar_rows * 8)?;

        let (syms, _buf_names, sig_names) = collect_symbols(&module);
        let sig_count = sig_names.len().max(1) as u32;
        let (signals, sig_start, sig_phy) = match SignalBlock::alloc(sig_count) {
            Ok(blk) if blk.start_id() >= NLSM_USER_FIRST => {
                let _ = blk.clear();
                let (st, ph) = (blk.start_id(), blk.phy());
                (Some(blk), st, ph)
            }
            Ok(blk) => {
                drop(blk);
                let _ = clear_signals(NLSM_USER_FIRST, sig_count);
                (
                    None,
                    NLSM_USER_FIRST,
                    NLSM_PHYS_BASE + u64::from(NLSM_USER_FIRST) * 4,
                )
            }
            Err(_) => {
                let _ = clear_signals(NLSM_USER_FIRST, sig_count);
                (
                    None,
                    NLSM_USER_FIRST,
                    NLSM_PHYS_BASE + u64::from(NLSM_USER_FIRST) * 4,
                )
            }
        };

        let map = C2cMap::from_dir(Path::new("/proc/ax_proc/c2c_map"));
        let local_chip_id = map.local_chip_id.unwrap_or(u32::from(setup.rank));
        let local_ep = RankInfo {
            rank: setup.rank,
            chip_id: local_chip_id,
            buf0_phy: setup.buf_out_hid_phy,
            buf1_phy: 0,
            sig_phy,
        };
        let ranks = (setup.exchange)(local_ep)?;

        let mut bind_table: HashMap<ChipAddress, u64> = HashMap::new();
        for (name, phy) in [
            ("unused", unused.phy),
            ("command", cmd_b1.phy),
            ("shared", sh_b1.phy),
            ("done", done_b1.phy),
        ] {
            bind_table.insert(
                ChipAddress {
                    name: name.into(),
                    chip: setup.rank,
                },
                to_beats(phy, name)?,
            );
        }
        for (idx, name) in sig_names.iter().enumerate() {
            bind_table.insert(
                ChipAddress {
                    name: name.clone(),
                    chip: setup.rank,
                },
                u64::from(sig_start + idx as u32),
            );
        }

        let mut remotes: Vec<RemoteMap> = Vec::new();
        let mut peer_sig_bases: HashMap<u8, u64> = HashMap::new();
        let mut peer_buf_mapped: HashMap<u8, u64> = HashMap::new();
        let find_ep = |peer_rank: u8| -> Result<RankInfo, String> {
            ranks
                .iter()
                .find(|e| e.rank == peer_rank)
                .copied()
                .ok_or_else(|| format!("missing C2C RankInfo for rank {peer_rank}"))
        };

        for sym in &syms {
            if bind_table.contains_key(sym) || sym.chip == setup.rank {
                continue;
            }
            if let Some(sidx) = sig_names.iter().position(|n| n == &sym.name) {
                let base = if let Some(&b) = peer_sig_bases.get(&sym.chip) {
                    b
                } else {
                    let ep = find_ep(sym.chip)?;
                    let b =
                        resolve_peer_addr(&map, ep.chip_id, ep.sig_phy, 4096, true, &mut remotes)?;
                    peer_sig_bases.insert(sym.chip, b);
                    b
                };
                let addr = base + (sidx as u64) * 4;
                if let Err(e) = map.check_1hop(addr) {
                    eprintln!(
                        "[warn] resident C2C 1-hop check {}@{}: {e}",
                        sym.name, sym.chip
                    );
                }
                bind_table.insert(sym.clone(), addr);
            }
        }

        // Populate `ar_table_b1` once: row 0 = local `buf_out_hid`, rows.
        let ar_words =
            unsafe { std::slice::from_raw_parts_mut(ar_table_b1.vir as *mut i32, ar_rows * 2) };
        ar_words.fill(0);
        let [lo0, hi0] = encode_addr(setup.buf_out_hid_phy);
        ar_words[0] = lo0;
        ar_words[1] = hi0;
        for (idx, rem) in cmds.all_reduce_remote.iter().enumerate() {
            let mapped = if let Some(&m) = peer_buf_mapped.get(&rem.chip) {
                m
            } else {
                let ep = find_ep(rem.chip)?;
                let m = resolve_peer_addr(
                    &map,
                    ep.chip_id,
                    ep.buf0_phy,
                    setup.buf_out_hid_bytes as u64,
                    false,
                    &mut remotes,
                )?;
                if let Err(e) = map.check_1hop(m) {
                    eprintln!(
                        "[warn] resident C2C 1-hop check {}@{}: {e}",
                        rem.name, rem.chip
                    );
                }
                peer_buf_mapped.insert(rem.chip, m);
                m
            };
            let [lo, hi] = encode_addr(mapped);
            ar_words[2 * (1 + idx)] = lo;
            ar_words[2 * (1 + idx) + 1] = hi;
        }
        dsb_sy();

        let bound = bind_module(&module, &bind_table)?;
        let axm = ax_tinyc::asm::write_axmodel(&bound)
            .map_err(|e| format!("encode GLM53 B=1 resident C2C axmodel: {e}"))?;
        let kernel_b1 = ctx
            .load_axmodel(&axm)
            .map_err(|e| format!("load GLM53 B=1 resident C2C kernel: {e}"))?;
        eprintln!(
            "glm53 resident C2C bound: rank={} chip={} out_phy={:#x} sig_start={} syms={} remotes={}",
            setup.rank,
            local_chip_id,
            setup.buf_out_hid_phy,
            sig_start,
            bind_table.len(),
            remotes.len()
        );

        let mut db = Self {
            ctx: ctx.clone(),
            kernel_b1,
            unused,
            cmd_b1,
            sh_b1,
            done_b1,
            moe_scales_b1,
            moe_table_b1,
            ar_table_b1: Some(ar_table_b1),
            _signals: signals,
            _remotes: remotes,
            cmds,
            seq: 0,
            stopped: true,
        };
        db.launch()?;
        Ok(db)
    }

    fn launch(&mut self) -> Result<(), String> {
        self.cmd_b1.as_mut_slice().fill(0);
        self.sh_b1.as_mut_slice().fill(0);
        self.done_b1.as_mut_slice().fill(0);
        dsb_sy();
        self.ctx
            .enqueue(
                &self.kernel_b1,
                &[self.unused.vir],
                &[self.cmd_b1.vir, self.sh_b1.vir, self.done_b1.vir],
            )
            .map_err(|e| format!("enqueue GLM53 B=1: {e}"))?;
        self.seq = 0;
        self.stopped = false;
        Ok(())
    }

    /// Runs `cmd`, optionally chaining resident C2C all-reduce.
    pub(crate) fn exec_cmd(
        &mut self,
        cmd: &CmdLayout,
        tbl_phy: u64,
        extra: &[(usize, i32)],
        chain_ar: bool,
    ) -> Result<bool, String> {
        let mut fl = [(0usize, 0i32); 40];
        let mut nf = 0usize;
        for &w in &cmd.select {
            fl[nf] = (w, 1);
            nf += 1;
        }
        for &ef in extra {
            fl[nf] = ef;
            nf += 1;
        }
        if chain_ar && let (Some(ar), Some(ar_tbl)) = (&self.cmds.all_reduce_hid, &self.ar_table_b1)
        {
            for &w in &ar.select {
                fl[nf] = (w, 1);
                nf += 1;
            }
            let tables = [(cmd.table, tbl_phy), (ar.table, ar_tbl.phy)];
            self.exec_raw(&fl[..nf], &tables)?;
            return Ok(true);
        }
        self.exec_raw(&fl[..nf], &[(cmd.table, tbl_phy)])?;
        Ok(false)
    }

    fn exec_raw(&mut self, flags: &[(usize, i32)], tables: &[(usize, u64)]) -> Result<(), String> {
        self.seq = self.seq.wrapping_add(1);
        if self.seq == 0 {
            self.seq = 1;
        }
        let (seq, words) = (self.seq, self.cmds.words);
        let cmd_p = self.cmd_b1.vir as *mut i32;
        let done_p = self.done_b1.vir as *const i32;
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
                    "GLM53 resident timeout seq={seq} done=[{d0},{d1},{d2},{d3}]"
                ));
            }
            core::hint::spin_loop();
        }
        Ok(())
    }

    fn bump_seq(&mut self) -> i32 {
        self.seq = self.seq.wrapping_add(1);
        if self.seq == 0 {
            self.seq = 1;
        }
        self.seq
    }

    pub(crate) fn stop_clean(&mut self) -> Result<(), String> {
        if self.stopped {
            return Ok(());
        }
        self.stopped = true;
        let seq = self.bump_seq();
        let cmd_p = self.cmd_b1.vir as *mut i32;
        unsafe {
            for k in 1..self.cmds.words {
                core::ptr::write_volatile(cmd_p.add(k), 0);
            }
            core::ptr::write_volatile(cmd_p.add(2), seq);
            dsb_sy();
            core::ptr::write_volatile(cmd_p, 1);
            dsb_sy();
        }
        self.ctx
            .finish()
            .map(|_| ())
            .map_err(|e| format!("GLM53 stop: {e}"))
    }
}

#[cfg(feature = "ax8860")]
impl Drop for Glm53Doorbell {
    fn drop(&mut self) {
        let _ = self.stop_clean();
    }
}

#[cfg(feature = "ax8860")]
fn resolve_peer_addr(
    map: &C2cMap,
    peer_chip: u32,
    peer_local_phy: u64,
    size: u64,
    is_signal: bool,
    remotes: &mut Vec<RemoteMap>,
) -> Result<u64, String> {
    let mut mmap_err = None;
    if peer_local_phy != 0 {
        if is_signal {
            let slot_off = peer_local_phy.saturating_sub(NLSM_PHYS_BASE);
            match RemoteMap::map(peer_chip, NLSM_PHYS_BASE, size.max(4096)) {
                Ok(rm) => {
                    let addr = rm.mapped_phy() + slot_off;
                    remotes.push(rm);
                    return Ok(addr);
                }
                Err(e) => mmap_err = Some(e.to_string()),
            }
        } else {
            match RemoteMap::map(peer_chip, peer_local_phy, size) {
                Ok(rm) => {
                    let addr = rm.mapped_phy();
                    remotes.push(rm);
                    return Ok(addr);
                }
                Err(e) => mmap_err = Some(e.to_string()),
            }
        }
    }
    if let Some(addr) = map.egress_addr(peer_chip, peer_local_phy, is_signal) {
        return Ok(addr);
    }
    Err(format!(
        "cannot map resident C2C {} for peer_chip={peer_chip} phy={peer_local_phy:#x} (mmap_remote: {})",
        if is_signal { "signal" } else { "buffer" },
        mmap_err.as_deref().unwrap_or("skipped")
    ))
}
