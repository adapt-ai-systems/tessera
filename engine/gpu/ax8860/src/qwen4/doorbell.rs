//! Persistent resident doorbell, slot mappers, and CMM wrapper.

#[cfg(feature = "ax8860")]
use super::math::dsb_sy;
#[cfg(all(feature = "ax8860", target_arch = "aarch64", target_os = "linux"))]
use super::math::{flush_range, inval_range};
#[cfg(feature = "ax8860")]
use std::fs;
#[cfg(feature = "ax8860")]
use std::path::PathBuf;
#[cfg(feature = "ax8860")]
use std::time::Instant;
#[cfg(feature = "ax8860")]
pub use tessera_gpukit::ax8860::{Context, Kernel, RemoteMap, SignalBlock};
#[cfg(feature = "ax8860")]
pub use tessera_gpukit::device::Device;

pub(crate) const B8_BATCH: usize = 8;
pub(crate) const B8_EXPERTS: usize = 64;
pub(crate) const B8_SLOTS: usize = 31 + 32 * (B8_EXPERTS / 32);
pub(crate) const B8_GROUPS: usize = 10 + (B8_EXPERTS / 32);

pub(crate) const B32_BATCH: usize = 32;
pub(crate) const B32_EXPERTS: usize = 256;
pub(crate) const B32_SLOTS: usize = 31 + 32 * (B32_EXPERTS / 32);
pub(crate) const B32_GROUPS: usize = 10 + (B32_EXPERTS / 32);

pub(crate) const MAX_BATCH: usize = B32_BATCH;
pub(crate) const QSA_CONTEXT: usize = 2048;
pub(crate) const QSA_BLOCK: usize = 1024;
pub(crate) const QSA_FLAGS: usize = 3 * (QSA_CONTEXT / QSA_BLOCK);
pub(crate) const ROUTER_ROUTES: usize = 384;
pub(crate) const LM_CHUNKS: usize = 9;
pub(crate) const LM_CHUNK_ROWS: usize = 27_648;
pub(crate) const GDN_OUT_ROWS: usize = 12_800;
pub(crate) const QSA_OUT_ROWS: usize = 10_240;
pub(crate) const PLE_OUT_ROWS: usize = 10_240;

/// Returns the embedded resident kernel source for Qwen4.
pub(crate) fn resident_source() -> &'static str {
    tessera_ax8860_kernels::QWEN4_RESIDENT
}

/// Parses a resident kernel source with embedded includes.
pub fn parse_resident(src: &str) -> Result<ax_tinyc::compile::Source, String> {
    ax_tinyc::compile::Source::with_files(src, &tessera_ax8860_kernels::read_kernel)
}

/// Compiles kernel source and extracts its raw `.neu` payload.
pub fn compile_neu(src: &str, defs: &[&str]) -> Result<Vec<u8>, String> {
    let parsed = parse_resident(src)?;
    let module = parsed.module(defs)?;
    let axmodel = ax_tinyc::asm::write_axmodel(&module)?;
    let span = ax_tinyc::axmodel::find_dot_neu_span(&axmodel)?;
    Ok(axmodel[span.offset..span.offset + span.len].to_vec())
}

#[inline(always)]
pub fn encode_addr(phy: u64) -> [i32; 2] {
    if phy == 0 {
        return [0, 0];
    }
    debug_assert_eq!(phy & 31, 0, "address {phy:#x} not 32-byte aligned");
    let q = phy >> 5;
    [q as i32, (q >> 32) as i32]
}

/// Computes the 6-flag `qsa_attend` mask and active column count.
#[inline]
pub(crate) fn qsa_flags(
    n_pos: usize,
    flag_word: usize,
) -> ([(usize, i32); QSA_FLAGS], usize, usize) {
    debug_assert!((1..=QSA_CONTEXT).contains(&n_pos));
    let mut flags = [(0usize, 0i32); QSA_FLAGS];
    let (mut nf, mut cols) = (0usize, 0usize);
    for b in 0..(QSA_CONTEXT / QSA_BLOCK) {
        let base = b * QSA_BLOCK;
        if n_pos > base {
            let last = (n_pos - base).min(QSA_BLOCK);
            let (sub, span) = if last <= 256 {
                (0usize, 256usize)
            } else if last <= 512 {
                (1usize, 512usize)
            } else {
                (2usize, 1024usize)
            };
            flags[nf] = (flag_word + 3 * b + sub, 1);
            nf += 1;
            cols = base + span;
        }
    }
    (flags, nf, cols)
}

/// Maps `n_unique` experts to 3-segment bitmask and ascending slots.
#[inline]
pub(crate) fn select_slots(n_unique: usize, max_blocks: usize) -> (u32, [usize; B32_SLOTS], usize) {
    let (a, b, c) = (n_unique % 8, (n_unique % 32) / 8, n_unique / 32);
    assert!(
        n_unique >= 1 && c <= max_blocks,
        "n_unique={n_unique} exceeds max_blocks={max_blocks}"
    );
    let mut slots = [0usize; B32_SLOTS];
    let (mut mask, mut ns) = (0u32, 0usize);
    if a > 0 {
        mask |= 1u32 << (a - 1);
        for s in 0..a {
            slots[ns] = s;
            ns += 1;
        }
    }
    if b > 0 {
        mask |= 1u32 << (6 + b);
        for s in 7..(7 + 8 * b) {
            slots[ns] = s;
            ns += 1;
        }
    }
    for j in 0..c {
        mask |= 1u32 << (10 + j);
        let base = 31 + 32 * j;
        for s in base..(base + 32) {
            slots[ns] = s;
            ns += 1;
        }
    }
    debug_assert_eq!(ns, n_unique);
    (mask, slots, ns)
}

#[derive(Clone, Debug)]
pub(crate) struct CmdLayout {
    pub(crate) select: Vec<usize>,
    pub(crate) table: usize,
    pub(crate) rows: usize,
    pub(crate) n_tensors: usize,
    pub(crate) flag_word: Option<usize>,
    pub(crate) flag_count: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct CmdSet {
    pub(crate) words: usize,
    pub(crate) mix: CmdLayout,
    pub(crate) mix_router: CmdLayout,
    pub(crate) step: CmdLayout,
    pub(crate) step_router: CmdLayout,
    pub(crate) gdn_in: CmdLayout,
    pub(crate) qsa_in: CmdLayout,
    pub(crate) gdn_conv: CmdLayout,
    pub(crate) gdn_state: CmdLayout,
    pub(crate) gdn_solve: CmdLayout,
    pub(crate) qsa_attend: CmdLayout,
    pub(crate) block_out: CmdLayout,
    pub(crate) head: CmdLayout,
    pub(crate) experts: CmdLayout,
    pub(crate) draft_in: Option<CmdLayout>,
    pub(crate) draft_qkv: Option<CmdLayout>,
    pub(crate) draft_out: Option<CmdLayout>,
    pub(crate) draft_small: Option<CmdLayout>,
    pub(crate) draft_block: Option<CmdLayout>,
}

impl CmdSet {
    pub(crate) fn from_source(source: &str, defs: &[&str]) -> Result<Self, String> {
        let parsed = parse_resident(source)?;
        let cmds = parsed.commands(defs)?;
        let opt = |name: &str| -> Option<CmdLayout> {
            cmds.commands
                .iter()
                .find(|c| c.name == name)
                .map(|c| CmdLayout {
                    select: c.select.iter().map(|&w| w as usize).collect(),
                    table: c.table as usize,
                    rows: c.rows as usize,
                    n_tensors: c.inputs.len() + c.outputs.len(),
                    flag_word: c.flags.first().map(|f| f.word as usize),
                    flag_count: c.flags.first().map_or(0, |f| f.count as usize),
                })
        };
        let req = |name: &str| -> Result<CmdLayout, String> {
            opt(name).ok_or_else(|| format!("missing resident command `{name}`"))
        };
        Ok(Self {
            words: cmds.words as usize,
            mix: req("mix")?,
            mix_router: req("mix_router")?,
            step: req("step")?,
            step_router: req("step_router")?,
            gdn_in: req("gdn_in")?,
            qsa_in: req("qsa_in")?,
            gdn_conv: req("gdn_conv")?,
            gdn_state: req("gdn_state")?,
            gdn_solve: req("gdn_solve")?,
            qsa_attend: req("qsa_attend")?,
            block_out: req("block_out")?,
            head: req("head")?,
            experts: req("experts")?,
            draft_in: opt("draft_in"),
            draft_qkv: opt("draft_qkv"),
            draft_out: opt("draft_out"),
            draft_small: opt("draft_small"),
            draft_block: opt("draft_block"),
        })
    }

    pub(crate) fn verify_layout(&self, max_slots: usize, max_groups: usize) -> Result<(), String> {
        let check = |ok: bool, msg: &str| ok.then_some(()).ok_or_else(|| msg.to_string());
        check(
            self.block_out.n_tensors == 5 && self.block_out.rows <= 8,
            "block_out layout",
        )?;
        check(
            self.experts.n_tensors == 4 + 4 * max_slots,
            "experts tensor count",
        )?;
        check(self.experts.flag_count == max_groups, "experts flag count")?;
        check(
            self.mix.n_tensors == 8 && self.mix_router.n_tensors == 11,
            "mix layout",
        )?;
        check(
            self.step.n_tensors == 15 && self.step.rows <= 16,
            "step layout",
        )?;
        check(
            self.step_router.n_tensors == 18 && self.step_router.rows <= 20,
            "step_router layout",
        )?;
        check(
            self.gdn_in.n_tensors == 5 && self.qsa_in.n_tensors == 5,
            "in_proj layout",
        )?;
        check(
            self.gdn_conv.n_tensors == 5 && self.gdn_conv.rows <= 8,
            "gdn_conv layout",
        )?;
        check(
            self.gdn_state.n_tensors == 3 && self.gdn_state.rows <= 8,
            "gdn_state layout",
        )?;
        check(
            self.gdn_solve.n_tensors == 10 && self.gdn_solve.rows <= 16,
            "gdn_solve layout",
        )?;
        check(
            self.qsa_attend.n_tensors == 8 && self.qsa_attend.rows <= 8,
            "qsa_attend layout",
        )?;
        check(
            self.qsa_attend.flag_count == QSA_FLAGS,
            "qsa_attend flag count",
        )?;
        check(self.head.n_tensors == 5, "head layout")?;
        if let Some(ref d) = self.draft_block {
            check(d.n_tensors == 9 && d.rows <= 16, "draft_block layout")?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DflashOp {
    Fc,
    Qkv,
    Out2048,
    Proj512,
    FfnBlock,
    LmHead,
}

pub(crate) trait DflashExec {
    fn run_dflash(&mut self, op: DflashOp, tbl_phy: u64) -> Result<(), String>;
    fn run_overlap<F: FnOnce()>(
        &mut self,
        op: DflashOp,
        tbl_phy: u64,
        overlap: F,
    ) -> Result<(), String>;
}

#[derive(Clone, Copy, Debug)]
pub struct ResidentKnobs {
    pub use_npu_step: bool,
    pub command_group: Option<u32>,
    pub dflash_all_lm_chunks: bool,
}

impl Default for ResidentKnobs {
    fn default() -> Self {
        Self {
            use_npu_step: true,
            command_group: None,
            dflash_all_lm_chunks: false,
        }
    }
}

#[cfg(feature = "ax8860")]
pub struct CmmBuf {
    ctx: Context,
    pub vir: u64,
    pub phy: u64,
    pub size: usize,
}

#[cfg(feature = "ax8860")]
unsafe impl Send for CmmBuf {}
#[cfg(feature = "ax8860")]
unsafe impl Sync for CmmBuf {}

#[cfg(feature = "ax8860")]
impl CmmBuf {
    pub fn alloc_cached(ctx: &Context, size: usize) -> Result<Self, String> {
        let alloc_sz = size.max(64);
        let vir = ctx
            .alloc_cached(alloc_sz)
            .map_err(|e| format!("CMM cached({alloc_sz}): {e}"))?;
        let phy = ctx.phys_addr(vir).map_err(|e| format!("phys_addr: {e}"))?;
        Ok(Self {
            ctx: ctx.clone(),
            vir,
            phy,
            size: alloc_sz,
        })
    }

    pub fn alloc_uncached(ctx: &Context, size: usize) -> Result<Self, String> {
        let alloc_sz = size.max(64);
        let vir = ctx
            .alloc(alloc_sz)
            .map_err(|e| format!("CMM uncached({alloc_sz}): {e}"))?;
        let phy = ctx.phys_addr(vir).map_err(|e| format!("phys_addr: {e}"))?;
        Ok(Self {
            ctx: ctx.clone(),
            vir,
            phy,
            size: alloc_sz,
        })
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.vir as *mut u8, self.size) }
    }

    #[inline]
    pub fn as_u16_mut(&mut self, count: usize) -> &mut [u16] {
        debug_assert!(count * 2 <= self.size);
        unsafe { std::slice::from_raw_parts_mut(self.vir as *mut u16, count) }
    }

    #[inline]
    pub fn flush(&self) -> Result<(), String> {
        self.ctx
            .flush_cache(self.vir, self.size)
            .map_err(|e| format!("flush: {e}"))
    }

    #[inline]
    pub fn invalidate(&self) -> Result<(), String> {
        self.ctx
            .invalidate_cache(self.vir, self.size)
            .map_err(|e| format!("invalidate: {e}"))
    }

    #[inline]
    pub fn flush_fast(&self, len: usize) -> Result<(), String> {
        let n = len.min(self.size);
        #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
        {
            unsafe { flush_range(self.vir as *const u8, n) };
            Ok(())
        }
        #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
        self.ctx
            .flush_cache(self.vir, n)
            .map_err(|e| format!("flush_fast: {e}"))
    }

    #[inline]
    pub fn inval_fast(&self, len: usize) -> Result<(), String> {
        let n = len.min(self.size);
        #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
        {
            unsafe { inval_range(self.vir as *const u8, n) };
            Ok(())
        }
        #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
        self.ctx
            .invalidate_cache(self.vir, n)
            .map_err(|e| format!("inval_fast: {e}"))
    }

    #[inline]
    pub fn flush_slice_fast(&self, off: usize, len: usize) -> Result<(), String> {
        let n = len.min(self.size.saturating_sub(off));
        if n == 0 {
            return Ok(());
        }
        #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
        {
            unsafe { flush_range((self.vir as *const u8).add(off), n) };
            Ok(())
        }
        #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
        self.ctx
            .flush_cache(self.vir + off as u64, n)
            .map_err(|e| format!("flush_slice_fast: {e}"))
    }
}

#[cfg(feature = "ax8860")]
impl Drop for CmmBuf {
    fn drop(&mut self) {
        if self.vir != 0 {
            self.ctx.free(self.vir);
            self.vir = 0;
        }
    }
}

#[cfg(feature = "ax8860")]
pub(crate) fn write_table(buf: &mut CmmBuf, addrs: &[u64]) -> Result<(), String> {
    let n_rows = (buf.size / 8).max(addrs.len());
    let words = unsafe { std::slice::from_raw_parts_mut(buf.vir as *mut i32, n_rows * 2) };
    words.fill(0);
    for (i, &phy) in addrs.iter().enumerate() {
        let [lo, hi] = encode_addr(phy);
        words[2 * i] = lo;
        words[2 * i + 1] = hi;
    }
    buf.flush()
}

/// Writes an NPU pointer table directly into uncached CMM.
#[cfg(feature = "ax8860")]
pub fn write_table_uncached(buf: &mut CmmBuf, addrs: &[u64]) {
    let words = unsafe { std::slice::from_raw_parts_mut(buf.vir as *mut i32, addrs.len() * 2) };
    for (i, &phy) in addrs.iter().enumerate() {
        let [lo, hi] = encode_addr(phy);
        words[2 * i] = lo;
        words[2 * i + 1] = hi;
    }
    dsb_sy();
}

#[cfg(feature = "ax8860")]
fn load_cached_kernel(
    ctx: &Context,
    cache_dir: Option<&PathBuf>,
    tag: &str,
    defs: &[&str],
) -> Result<Kernel, String> {
    let cache_path = cache_dir.map(|d| d.join(format!("{tag}.neu")));
    let neu = if let Some(ref p) = cache_path {
        if p.exists() {
            fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))?
        } else {
            let bytes = compile_neu(resident_source(), defs)?;
            let _ = fs::write(p, &bytes);
            bytes
        }
    } else {
        compile_neu(resident_source(), defs)?
    };
    ctx.load_neu(&neu)
        .map_err(|e| format!("load_neu({tag}): {e}"))
}

#[cfg(feature = "ax8860")]
pub(crate) struct Doorbell {
    // Drop stops NPU before freeing CMM.
    ctx: Context,
    kernel_b8: Kernel,
    kernel_b32: Kernel,
    unused: CmmBuf,
    cmd_b8: CmmBuf,
    sh_b8: CmmBuf,
    done_b8: CmmBuf,
    cmd_b32: CmmBuf,
    sh_b32: CmmBuf,
    done_b32: CmmBuf,
    pub(crate) moe_scales: CmmBuf,
    pub(crate) moe_table: CmmBuf,
    pub(crate) moe_scales_b32: CmmBuf,
    pub(crate) moe_table_b32: CmmBuf,
    cmds_b8: CmdSet,
    cmds_b32: CmdSet,
    pub(crate) cmds: CmdSet,
    active_batch: usize,
    active_words: usize,
    seq: i32,
    stopped: bool,
    last_done: Option<Instant>,
    pub(crate) cmd_count: usize,
    pub(crate) cmd_gap_us: f64,
    pub(crate) cmd_gap_samples: usize,
}

#[cfg(feature = "ax8860")]
impl Doorbell {
    pub(crate) fn start(
        ctx: &Context,
        cache_dir: Option<PathBuf>,
        knobs: ResidentKnobs,
    ) -> Result<Self, String> {
        if let Some(ref d) = cache_dir {
            let _ = fs::create_dir_all(d);
        }
        let cg_tag = knobs
            .command_group
            .map_or_else(|| "def".into(), |n| n.to_string());
        let p_cg = knobs.command_group.map(|n| format!("command_group={n}"));
        let p_rt = format!("routes={ROUTER_ROUTES}");
        let p_b8 = format!("batch={B8_BATCH}");
        let p_e8 = format!("experts={B8_EXPERTS}");
        let mut defs_b8 = vec![
            "n_cores=4",
            p_b8.as_str(),
            p_e8.as_str(),
            p_rt.as_str(),
            "drafter=1",
            "compressed=0",
        ];
        if let Some(ref cg) = p_cg {
            defs_b8.push(cg.as_str());
        }
        let cmds_b8 = CmdSet::from_source(resident_source(), &defs_b8)?;
        cmds_b8.verify_layout(B8_SLOTS, B8_GROUPS)?;
        let tag_b8 = format!("qwen4_res_b8_e{B8_EXPERTS}_r{ROUTER_ROUTES}_cg{cg_tag}_d1_v04");
        let kernel_b8 = load_cached_kernel(ctx, cache_dir.as_ref(), &tag_b8, &defs_b8)?;

        let p_b32 = format!("batch={B32_BATCH}");
        let p_e32 = format!("experts={B32_EXPERTS}");
        let mut defs_b32 = vec![
            "n_cores=4",
            p_b32.as_str(),
            p_e32.as_str(),
            p_rt.as_str(),
            "drafter=0",
            "compressed=0",
        ];
        if let Some(ref cg) = p_cg {
            defs_b32.push(cg.as_str());
        }
        let cmds_b32 = CmdSet::from_source(resident_source(), &defs_b32)?;
        cmds_b32.verify_layout(B32_SLOTS, B32_GROUPS)?;
        let tag_b32 = format!("qwen4_res_b32_e{B32_EXPERTS}_r{ROUTER_ROUTES}_cg{cg_tag}_d0_v04");
        let kernel_b32 = load_cached_kernel(ctx, cache_dir.as_ref(), &tag_b32, &defs_b32)?;

        let alloc_zero = |sz: usize| -> Result<CmmBuf, String> {
            let mut b = CmmBuf::alloc_uncached(ctx, sz)?;
            b.as_mut_slice().fill(0);
            Ok(b)
        };
        let unused = alloc_zero(32)?;
        let cmd_b8 = alloc_zero(cmds_b8.words * 4)?;
        let sh_b8 = alloc_zero(cmds_b8.words * 4)?;
        let done_b8 = alloc_zero(4 * cmds_b8.words * 4)?;
        let cmd_b32 = alloc_zero(cmds_b32.words * 4)?;
        let sh_b32 = alloc_zero(cmds_b32.words * 4)?;
        let done_b32 = alloc_zero(4 * cmds_b32.words * 4)?;
        let moe_scales = alloc_zero(B8_SLOTS * (1 + B8_BATCH) * 16 * 2)?;
        let moe_table = alloc_zero(4096)?;
        let moe_scales_b32 = alloc_zero(B32_SLOTS * (1 + B32_BATCH) * 16 * 2)?;
        let moe_table_b32 = alloc_zero(16384)?;
        dsb_sy();

        ctx.set_wait_tuning(200, 5_000);
        ctx.enqueue(
            &kernel_b8,
            &[unused.vir],
            &[cmd_b8.vir, sh_b8.vir, done_b8.vir],
        )
        .map_err(|e| format!("enqueue B=8 resident: {e}"))?;
        let cmds = cmds_b8.clone();
        let active_words = cmds_b8.words;
        Ok(Self {
            ctx: ctx.clone(),
            kernel_b8,
            kernel_b32,
            unused,
            cmd_b8,
            sh_b8,
            done_b8,
            cmd_b32,
            sh_b32,
            done_b32,
            moe_scales,
            moe_table,
            moe_scales_b32,
            moe_table_b32,
            cmds_b8,
            cmds_b32,
            cmds,
            active_batch: B8_BATCH,
            active_words,
            seq: 0,
            stopped: false,
            last_done: None,
            cmd_count: 0,
            cmd_gap_us: 0.0,
            cmd_gap_samples: 0,
        })
    }

    pub(crate) fn switch_batch(&mut self, batch: usize) -> Result<(), String> {
        debug_assert!(batch == B8_BATCH || batch == B32_BATCH);
        if self.active_batch == batch && !self.stopped {
            return Ok(());
        }
        self.stop_clean()?;
        let (words, cmds) = if batch == B32_BATCH {
            self.cmd_b32.as_mut_slice().fill(0);
            self.sh_b32.as_mut_slice().fill(0);
            self.done_b32.as_mut_slice().fill(0);
            dsb_sy();
            self.ctx
                .enqueue(
                    &self.kernel_b32,
                    &[self.unused.vir],
                    &[self.cmd_b32.vir, self.sh_b32.vir, self.done_b32.vir],
                )
                .map_err(|e| format!("enqueue B=32: {e}"))?;
            (self.cmds_b32.words, self.cmds_b32.clone())
        } else {
            self.cmd_b8.as_mut_slice().fill(0);
            self.sh_b8.as_mut_slice().fill(0);
            self.done_b8.as_mut_slice().fill(0);
            dsb_sy();
            self.ctx
                .enqueue(
                    &self.kernel_b8,
                    &[self.unused.vir],
                    &[self.cmd_b8.vir, self.sh_b8.vir, self.done_b8.vir],
                )
                .map_err(|e| format!("enqueue B=8: {e}"))?;
            (self.cmds_b8.words, self.cmds_b8.clone())
        };
        self.active_batch = batch;
        self.active_words = words;
        self.cmds = cmds;
        self.seq = 0;
        self.stopped = false;
        self.last_done = None;
        Ok(())
    }

    pub(crate) fn reset_gap(&mut self) {
        self.last_done = None;
    }

    pub(crate) fn take_stats(&mut self) -> (usize, f64, usize) {
        let out = (self.cmd_count, self.cmd_gap_us, self.cmd_gap_samples);
        (self.cmd_count, self.cmd_gap_us, self.cmd_gap_samples) = (0, 0.0, 0);
        out
    }

    #[inline]
    pub(crate) fn exec_cmd<F: FnOnce()>(
        &mut self,
        flags: &[(usize, i32)],
        tables: &[(usize, u64)],
        overlap: F,
    ) -> Result<(), String> {
        if let Some(prev) = self.last_done {
            self.cmd_gap_us += prev.elapsed().as_secs_f64() * 1e6;
            self.cmd_gap_samples += 1;
        }
        self.seq = self.seq.wrapping_add(1);
        if self.seq == 0 {
            self.seq = 1;
        }
        let (seq, words) = (self.seq, self.active_words);
        let (cmd_p, done_p) = if self.active_batch == B32_BATCH {
            (
                self.cmd_b32.vir as *mut i32,
                self.done_b32.vir as *const i32,
            )
        } else {
            (self.cmd_b8.vir as *mut i32, self.done_b8.vir as *const i32)
        };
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
        overlap();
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
            if (spins & 0xffff) == 0 && t_wait.elapsed().as_secs() >= 5 {
                self.stopped = true;
                return Err(format!(
                    "Resident B={} timeout at seq={seq} done=[{d0},{d1},{d2},{d3}]",
                    self.active_batch
                ));
            }
            core::hint::spin_loop();
        }
        self.cmd_count += 1;
        self.last_done = Some(Instant::now());
        Ok(())
    }

    #[inline]
    pub(crate) fn exec_many<F: FnOnce()>(
        &mut self,
        ops: &[(&CmdLayout, u64)],
        extra: &[(usize, i32)],
        overlap: F,
    ) -> Result<(), String> {
        let mut fl = [(0usize, 0i32); 40];
        let mut tbls = [(0usize, 0u64); 10];
        let mut nf = 0usize;
        for (idx, &(cmd, phy)) in ops.iter().enumerate() {
            for &w in &cmd.select {
                fl[nf] = (w, 1);
                nf += 1;
            }
            tbls[idx] = (cmd.table, phy);
        }
        for &ef in extra {
            fl[nf] = ef;
            nf += 1;
        }
        self.exec_cmd(&fl[..nf], &tbls[..ops.len()], overlap)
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
        let cmd_p = if self.active_batch == B32_BATCH {
            self.cmd_b32.vir as *mut i32
        } else {
            self.cmd_b8.vir as *mut i32
        };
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
        self.ctx
            .finish()
            .map_err(|e| format!("resident stop: {e}"))?;
        Ok(())
    }
}

#[cfg(feature = "ax8860")]
impl Drop for Doorbell {
    fn drop(&mut self) {
        let _ = self.stop_clean();
    }
}

#[cfg(feature = "ax8860")]
impl DflashExec for Doorbell {
    fn run_dflash(&mut self, op: DflashOp, tbl_phy: u64) -> Result<(), String> {
        self.run_overlap(op, tbl_phy, || {})
    }

    fn run_overlap<F: FnOnce()>(
        &mut self,
        op: DflashOp,
        tbl_phy: u64,
        overlap: F,
    ) -> Result<(), String> {
        if self.active_batch != B8_BATCH {
            self.switch_batch(B8_BATCH)?;
        }
        let cmd = match op {
            DflashOp::Fc => self.cmds.draft_in.clone().ok_or("missing draft_in")?,
            DflashOp::Qkv => self.cmds.draft_qkv.clone().ok_or("missing draft_qkv")?,
            DflashOp::Out2048 => self.cmds.draft_out.clone().ok_or("missing draft_out")?,
            DflashOp::Proj512 => self.cmds.draft_small.clone().ok_or("missing draft_small")?,
            DflashOp::FfnBlock => self.cmds.draft_block.clone().ok_or("missing draft_block")?,
            DflashOp::LmHead => self.cmds.head.clone(),
        };
        self.exec_many(&[(&cmd, tbl_phy)], &[], overlap)
    }
}
