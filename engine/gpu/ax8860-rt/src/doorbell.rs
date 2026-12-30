//! Generic OCM-resident AX8860P doorbell session and command layouts.

use crate::cmm::{CmmBuf, dsb_sy, encode_addr};
use crate::driver::{Driver, KernelHandle, RemoteMap, SignalBlock};
use std::time::Instant;

pub const MAX_EXPERT_SLOTS: usize = 31 + 32 * 8;

/// Parses a resident kernel source using embedded Tessera kernel includes.
pub fn parse_resident(src: &str) -> Result<ax_tinyc::compile::Source, String> {
    ax_tinyc::compile::Source::with_files(src, &tessera_ax8860_kernels::read_kernel)
}

/// Compiles kernel source into an `ax_tinyc` assembly module.
pub fn compile_module(src: &str, defs: &[&str]) -> Result<ax_tinyc::asm::Module, String> {
    parse_resident(src)?.module(defs)
}

/// Compiles kernel source and extracts its raw `.neu` payload.
pub fn compile_neu(src: &str, defs: &[&str]) -> Result<Vec<u8>, String> {
    let module = compile_module(src, defs)?;
    let axmodel = ax_tinyc::asm::write_axmodel(&module)?;
    let span = ax_tinyc::axmodel::find_dot_neu_span(&axmodel)?;
    Ok(axmodel[span.offset..span.offset + span.len].to_vec())
}

/// Maps `n_unique` experts to 3-segment bitmask and ascending slot indices.
#[inline]
pub fn select_slots(n_unique: usize, max_blocks: usize) -> (u32, [usize; MAX_EXPERT_SLOTS], usize) {
    let (a, b, c) = (n_unique % 8, (n_unique % 32) / 8, n_unique / 32);
    assert!(
        n_unique >= 1 && c <= max_blocks,
        "n_unique={n_unique} exceeds max_blocks={max_blocks}"
    );
    let mut slots = [0usize; MAX_EXPERT_SLOTS];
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

/// Parsed command-word layout for one resident kernel command.
#[derive(Clone, Debug)]
pub struct CmdLayout {
    pub select: Vec<usize>,
    pub table: usize,
    pub rows: usize,
    pub n_tensors: usize,
    pub flag_word: Option<usize>,
    pub flag_count: usize,
}

impl CmdLayout {
    /// Extracts one named command layout from a compiled command table.
    pub fn find(cmds: &ax_tinyc::compile::Commands, name: &str) -> Option<Self> {
        cmds.commands.iter().find(|c| c.name == name).map(|c| Self {
            select: c.select.iter().map(|&w| w as usize).collect(),
            table: c.table as usize,
            rows: c.rows as usize,
            n_tensors: c.inputs.len() + c.outputs.len(),
            flag_word: c.flags.first().map(|f| f.word as usize),
            flag_count: c.flags.first().map_or(0, |f| f.count as usize),
        })
    }
}

/// Configuration for a generic resident doorbell session.
#[derive(Clone, Copy, Debug)]
pub struct DoorbellConfig {
    pub words: usize,
    pub n_cores: usize,
    pub timeout_ms: u64,
}

/// Generic OCM-resident AX8860P doorbell session with RAII teardown.
pub struct DoorbellSession {
    drv: Driver,
    _kernel: KernelHandle,
    _signals: Option<SignalBlock>,
    _remotes: Vec<RemoteMap>,
    unused: CmmBuf,
    cmd: CmmBuf,
    shadow: CmmBuf,
    done: CmmBuf,
    cfg: DoorbellConfig,
    seq: u32,
    running: bool,
}

impl DoorbellSession {
    /// Starts a resident kernel session on `drv`.
    pub fn start(
        drv: &Driver,
        kernel: KernelHandle,
        cfg: DoorbellConfig,
        signals: Option<SignalBlock>,
        remotes: Vec<RemoteMap>,
    ) -> Result<Self, String> {
        let unused = CmmBuf::alloc_uncached(drv, 64)?;
        let mut cmd = CmmBuf::alloc_uncached(drv, cfg.words * 4)?;
        let mut shadow = CmmBuf::alloc_uncached(drv, cfg.words * 4)?;
        let mut done = CmmBuf::alloc_uncached(drv, cfg.n_cores * cfg.words * 4)?;
        cmd.as_mut_slice().fill(0);
        shadow.as_mut_slice().fill(0);
        done.as_mut_slice().fill(0);
        dsb_sy();
        drv.set_wait_tuning(200, 0);
        let ins = [unused.vir, cmd.vir, shadow.vir];
        let outs = [done.vir];
        drv.enqueue(&kernel, &ins, &outs)?;
        Ok(Self {
            drv: drv.clone(),
            _kernel: kernel,
            _signals: signals,
            _remotes: remotes,
            unused,
            cmd,
            shadow,
            done,
            cfg,
            seq: 0,
            running: true,
        })
    }

    /// Launches one resident command and waits for completion.
    pub fn launch_one(&mut self, cmd: &CmdLayout, tbl_phy: u64) -> Result<(), String> {
        self.launch_ops(&[(cmd, tbl_phy, None)])
    }

    /// Launches two fused resident commands under one doorbell sequence.
    pub fn launch_pair(
        &mut self,
        first: &CmdLayout,
        first_tbl: u64,
        second: &CmdLayout,
        second_tbl: u64,
    ) -> Result<(), String> {
        self.launch_ops(&[(first, first_tbl, None), (second, second_tbl, None)])
    }

    /// Launches one command with an active flag bitmask.
    pub fn launch_masked(
        &mut self,
        cmd: &CmdLayout,
        tbl_phy: u64,
        flag_mask: u32,
    ) -> Result<(), String> {
        self.launch_ops(&[(cmd, tbl_phy, Some(flag_mask))])
    }

    /// Writes selected commands, rings the doorbell, and waits for `seq`.
    pub fn launch_ops(&mut self, ops: &[(&CmdLayout, u64, Option<u32>)]) -> Result<(), String> {
        if !self.running {
            return Err("doorbell session stopped".into());
        }
        self.seq = self.seq.wrapping_add(1).max(1);
        let seq = self.seq;
        let words = self.cmd.as_u32_mut(self.cfg.words);
        words.fill(0);
        for &(layout, tbl_phy, mask) in ops {
            for &w in &layout.select {
                words[w] = 1;
            }
            let [lo, hi] = encode_addr(tbl_phy);
            words[layout.table] = lo as u32;
            words[layout.table + 1] = hi as u32;
            if let (Some(fw), Some(m)) = (layout.flag_word, mask) {
                for bit in 0..layout.flag_count.min(32) {
                    words[fw + bit] = (m >> bit) & 1;
                }
            }
        }
        words[1] = 1;
        words[2] = seq;
        dsb_sy();
        unsafe { std::ptr::write_volatile(words.as_mut_ptr(), 1u32) };
        dsb_sy();
        self.wait_seq(seq)
    }

    /// Spins until every core's completion slot reaches `seq`.
    pub fn wait_seq(&self, seq: u32) -> Result<(), String> {
        let base = self.done.vir as *const u32;
        let stride = self.cfg.words;
        let t0 = Instant::now();
        let mut spins = 0u32;
        loop {
            let mut ready = true;
            for c in 0..self.cfg.n_cores {
                let got = unsafe { std::ptr::read_volatile(base.add(c * stride + 2)) };
                if got != seq {
                    ready = false;
                    break;
                }
            }
            if ready {
                dsb_sy();
                return Ok(());
            }
            spins = spins.wrapping_add(1);
            if (spins & 4095) == 0
                && self.cfg.timeout_ms > 0
                && t0.elapsed().as_millis() as u64 >= self.cfg.timeout_ms
            {
                return Err(format!("doorbell seq {seq} timed out"));
            }
            std::hint::spin_loop();
        }
    }

    /// Halts the resident loop and drains the stream.
    pub fn stop(&mut self) -> Result<(), String> {
        if !self.running {
            return Ok(());
        }
        self.running = false;
        self.seq = self.seq.wrapping_add(1).max(1);
        let seq = self.seq;
        let words = self.cmd.as_u32_mut(self.cfg.words);
        words.fill(0);
        words[1] = 0;
        words[2] = seq;
        dsb_sy();
        unsafe { std::ptr::write_volatile(words.as_mut_ptr(), 1u32) };
        dsb_sy();
        let _ = self.wait_seq(seq);
        let _ = (&self.unused.phy, &self.shadow.phy);
        self.drv.drain(false)
    }
}

impl Drop for DoorbellSession {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}
