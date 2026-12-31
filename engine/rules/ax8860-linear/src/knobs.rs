//! Standard Tessera knob table for AX8860P resident kernels.

use tessera_ax8860_kernels::{HwProfile, KNOB_KERNEL, KernelKnobs};
use tessera_lower::Knobs;

tessera_lower::knob_table! {
    kernel "ax8860_resident" as ResidentTune;
    n_cores = 4, knob 1..=4;
    buffers = 4, knob 1..=64;
    up_buffers = 2, knob 1..=64;
    down_buffers = 2, knob 1..=16;
    c2c_channels = 2, knob 1..=2;
    program_bytes, knob 1024..=7_258_112, unset;
    compressed = 0, knob ["off", "on"];
    command_group, knob 1..=64, unset;
    joined = 2, knob 1..=20;
    split_experts_apart = 0, knob ["strided", "apart"];
    tier_exp_lo, knob 4..=65_536, unset;
    tier_exp_hi, knob 4..=65_536, unset;
    tier_exp_joined, knob 1..=20, unset;
    prefill_chunk_rows = 2048, knob 128..=1_048_576;
    resident_refresh_secs = 20, knob 1..=3600;
    engram_ram_cache = 0, knob ["off", "on"];
    engram_cache_mib, knob 64..=1_048_576, unset;
}

/// Reads AX8860P `KernelKnobs` from standard Tessera `Knobs`.
pub fn read_knobs(knobs: &Knobs, batch: Option<usize>, chip: &str) -> Result<KernelKnobs, String> {
    let rows = batch.map(|b| b as u64);
    let scoped = knobs.for_plan(rows, chip);
    let t = ResidentTune::of(&scoped);
    let mut out = KernelKnobs::from_lookup(|name| scoped.get(KNOB_KERNEL, name).map(|v| v as u64))?;
    out.n_cores = t.n_cores() as u32;
    out.buffers = t.buffers() as u32;
    out.up_buffers = t.up_buffers() as u32;
    out.down_buffers = t.down_buffers() as u32;
    out.c2c_channels = t.c2c_channels() as u32;
    out.program_bytes = t.program_bytes().map(|v| v as u32);
    out.compressed = t.compressed() != 0;
    out.command_group = t.command_group().map(|v| v as u32);
    out.joined = t.joined() as u32;
    out.split_experts_apart = t.split_experts_apart() != 0;
    out.tier_exp_lo = t.tier_exp_lo();
    out.tier_exp_hi = t.tier_exp_hi();
    out.tier_exp_joined = t.tier_exp_joined();
    out.prefill_chunk_rows = t.prefill_chunk_rows();
    out.resident_refresh_secs = t.resident_refresh_secs() as u64;
    out.engram_ram_cache = t.engram_ram_cache() != 0;
    out.engram_cache_mib = t.engram_cache_mib();
    if rows.is_none() {
        let knee = HwProfile::AX8860P.nvfp4_knee_batch;
        if !out.batch_buckets.contains(&knee) {
            out.batch_buckets.push(knee);
        }
    }
    out.validate()?;
    Ok(out)
}
