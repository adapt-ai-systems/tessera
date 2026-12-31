//! Runtime and kernel-compile tuning parameters for DS4.1-Flash on AX8860P.

/// Per-batch-tier compile parameters for `ds41_turbo*.kernel`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierTune {
    pub batch: u16,
    pub exp_lo: u16,
    pub exp_hi: u16,
    pub exp_joined: u16,
    pub prog_kb: u16,
}

/// Runtime and kernel-compile tuning knobs for the DS4.1 AX8860P runner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ds41Tune {
    pub c2c_channels: u8,
    pub up_buffers: u8,
    pub down_buffers: u8,
    pub pipe_buffers: u8,
    pub attn_out_early: u8,
    pub attn_out_abufs: u8,
    pub attn_short_window: u16,
    pub attn_split_cores: u8,
    pub prefill_chunk_rows: u32,
    pub resident_refresh_secs: u16,
    pub engram_ram_margin_gib: u16,
    pub tiers: Vec<TierTune>,
}

impl Default for Ds41Tune {
    fn default() -> Self {
        Self {
            c2c_channels: 2,
            up_buffers: 3,
            down_buffers: 3,
            pipe_buffers: 4,
            attn_out_early: 4,
            attn_out_abufs: 2,
            attn_short_window: 256,
            attn_split_cores: 1,
            prefill_chunk_rows: 0,
            resident_refresh_secs: 20,
            engram_ram_margin_gib: 16,
            tiers: [1usize, 2, 4, 6, 8, 16]
                .into_iter()
                .map(TierTune::for_batch)
                .collect(),
        }
    }
}

impl TierTune {
    /// Default silicon-verified tier parameters for `batch`.
    pub fn for_batch(batch: usize) -> Self {
        let (elo, ehi) = tier_exp_slices(batch);
        Self {
            batch: batch as u16,
            exp_lo: elo as u16,
            exp_hi: ehi as u16,
            exp_joined: tier_exp_joined(batch) as u16,
            prog_kb: tier_prog_kb(batch) as u16,
        }
    }
}

/// Snaps `v` to the largest valid `exp_joined` divisor of `40`.
pub fn valid_exp_joined(v: usize) -> usize {
    let mut best = 1usize;
    for d in [1usize, 2, 4, 5, 8, 10, 20, 40] {
        if d <= v {
            best = d;
        }
    }
    best
}

/// Returns `(exp_lo, exp_hi)` TP=4 slice counts for a batch tier.
pub fn tier_exp_slices(batch: usize) -> (usize, usize) {
    match batch {
        1 => (32, 36),
        2 => (48, 64),
        4 => (64, 116),
        8 => (128, 192),
        16 => (128, 288),
        _ => (64, 128),
    }
}

/// Returns OCM program budget in KiB for a batch tier.
pub fn tier_prog_kb(batch: usize) -> usize {
    match batch {
        16 => 2624,
        8 => 2304,
        _ => 1920,
    }
}

/// Returns `exp_joined` parameter for `split_experts_nvfp4`.
pub(crate) fn tier_exp_joined(_batch: usize) -> usize {
    40
}

impl Ds41Tune {
    /// Resolves effective tier compile parameters for `batch`.
    pub fn tier(&self, batch: usize) -> TierTune {
        if let Some(&t) = self.tiers.iter().find(|t| t.batch as usize == batch) {
            return t;
        }
        TierTune::for_batch(batch)
    }

    /// Builds `ax-tinyc` parameter definitions for `ds41_turbo*.kernel`.
    pub fn kernel_defs(&self, batch: usize) -> Vec<String> {
        let t = self.tier(batch);
        let (short_win, short_sel, split) = if self.attn_short_window > 256 {
            (512usize, 0usize, 0usize)
        } else {
            (256usize, 256usize, usize::from(self.attn_split_cores > 0))
        };
        let split_eff = if short_win == 256 { split.max(1) } else { 0 };
        vec![
            format!("batch={batch}"),
            format!("exp_lo={}", t.exp_lo),
            format!("exp_hi={}", t.exp_hi),
            format!("prog_kb={}", t.prog_kb),
            format!("exp_joined={}", valid_exp_joined(t.exp_joined as usize)),
            format!("up_buffers={}", self.up_buffers.clamp(1, 8)),
            format!("down_buffers={}", self.down_buffers.clamp(1, 8)),
            format!("pipe_buffers={}", self.pipe_buffers.clamp(1, 8)),
            format!("attn_short_window={short_win}"),
            format!("attn_short_selected={short_sel}"),
            format!("attn_split_cores={split_eff}"),
            format!("attn_out_early={}", self.attn_out_early.min(10)),
            format!("attn_out_abufs={}", self.attn_out_abufs.clamp(1, 4)),
        ]
    }

    /// True if `attn_win` short-context kernel covers `(n_win, n_sel)`.
    pub fn use_short_attn(&self, n_win: usize, n_sel: usize) -> bool {
        if self.attn_short_window == 0 {
            false
        } else if self.attn_short_window <= 256 {
            n_win <= 256 && n_sel <= 256
        } else {
            n_sel == 0
        }
    }

    /// Compiles `DS41_TURBO_C2C` for `batch` and returns unique OCM `.code` count.
    pub fn compile_c2c_check(&self, batch: usize) -> Result<(usize, usize), String> {
        let parsed = tessera_ax8860::qwen4::doorbell::parse_resident(
            tessera_ax8860_kernels::DS41_TURBO_C2C,
        )?;
        let s = self.kernel_defs(batch);
        let ch_s = format!("channels={}", self.c2c_channels.clamp(1, 2));
        let mut defs: Vec<&str> = Vec::with_capacity(s.len() + 5);
        defs.push("n_cores=4");
        defs.extend(s.iter().map(String::as_str));
        defs.extend(["rounds=2", "rank=0", ch_s.as_str(), "compressed=0"]);
        let m = parsed.module(&defs)?;
        let mut addrs: Vec<u32> = m.cores[0]
            .code
            .iter()
            .filter_map(|c| c.ocm.first().copied())
            .collect();
        let total = addrs.len();
        addrs.sort_unstable();
        addrs.dedup();
        Ok((addrs.len(), total))
    }

    /// Appends binary wire encoding of these knobs to `out`.
    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&[
            self.c2c_channels,
            self.up_buffers,
            self.down_buffers,
            self.pipe_buffers,
            self.attn_out_early,
            self.attn_out_abufs,
            self.attn_split_cores,
        ]);
        for v in [
            u32::from(self.attn_short_window),
            self.prefill_chunk_rows,
            u32::from(self.resident_refresh_secs),
            u32::from(self.engram_ram_margin_gib),
            self.tiers.len() as u32,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for tr in &self.tiers {
            for v in [tr.batch, tr.exp_lo, tr.exp_hi, tr.exp_joined, tr.prog_kb] {
                out.extend_from_slice(&u32::from(v).to_le_bytes());
            }
        }
    }

    /// Reads binary wire encoding from a worker config frame.
    pub(crate) fn decode(rd: &mut super::turbo_proto::Reader<'_>) -> Result<Self, String> {
        let (c2c_channels, up_buffers, down_buffers, pipe_buffers) =
            (rd.u8()?, rd.u8()?, rd.u8()?, rd.u8()?);
        let (attn_out_early, attn_out_abufs, attn_split_cores) = (rd.u8()?, rd.u8()?, rd.u8()?);
        let attn_short_window = rd.u32()? as u16;
        let prefill_chunk_rows = rd.u32()?;
        let resident_refresh_secs = rd.u32()? as u16;
        let engram_ram_margin_gib = rd.u32()? as u16;
        let nt = rd.u32()? as usize;
        let mut tiers = Vec::with_capacity(nt);
        for _ in 0..nt {
            tiers.push(TierTune {
                batch: rd.u32()? as u16,
                exp_lo: rd.u32()? as u16,
                exp_hi: rd.u32()? as u16,
                exp_joined: rd.u32()? as u16,
                prog_kb: rd.u32()? as u16,
            });
        }
        Ok(Self {
            c2c_channels,
            up_buffers,
            down_buffers,
            pipe_buffers,
            attn_out_early,
            attn_out_abufs,
            attn_short_window,
            attn_split_cores,
            prefill_chunk_rows,
            resident_refresh_secs,
            engram_ram_margin_gib,
            tiers,
        })
    }
}
