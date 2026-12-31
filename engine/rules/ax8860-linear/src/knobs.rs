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
    joined = 2, knob 1..=40;
    split_experts_apart = 0, knob ["strided", "apart"];
    split_experts_most = 8, knob 1..=8;
    param_buffers = 16, knob 1..=1024;
    attn_split_cores = 1, knob ["heads", "context"];
    attn_kv_tile = 128, knob 64..=128;
    attn_q_tile = 384, knob 128..=384;
    attn_slot_buffers = 1, knob 1..=2;
    short_window = 256, knob 0..=8192;
    short_selected = 256, knob 0..=8192;
    attn_out_buffers = 2, knob 1..=64;
    attn_out_b_buffers = 10, knob 1..=32;
    mxfp8_pass = 768, knob 512..=768;
    attn_out_early = 4, knob 0..=1024;
    attn_in_early = 8, knob 1..=1024;
    mxfp8_sum_buffers = 4, knob 1..=1024;
    w4a8_pass_in = 1024, knob 512..=1024;
    w4a8_buffers = 2, knob 1..=8;
    ddr_pad_bytes = 256, knob 0..=4096;
    tier_exp_lo, knob 4..=65_536, unset;
    tier_exp_hi, knob 4..=65_536, unset;
    tier_exp_joined, knob 1..=40, unset;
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
    out.split_experts_most = t.split_experts_most() as u32;
    out.param_buffers = t.param_buffers() as u32;
    out.attn_split_cores = t.attn_split_cores() != 0;
    out.attn_kv_tile = t.attn_kv_tile() as u32;
    out.attn_q_tile = t.attn_q_tile() as u32;
    out.attn_slot_buffers = t.attn_slot_buffers() as u32;
    out.short_window = t.short_window() as u32;
    out.short_selected = t.short_selected() as u32;
    out.attn_out_buffers = t.attn_out_buffers() as u32;
    out.attn_out_b_buffers = t.attn_out_b_buffers() as u32;
    out.mxfp8_pass = t.mxfp8_pass() as u32;
    out.attn_out_early = t.attn_out_early() as u32;
    out.attn_in_early = t.attn_in_early() as u32;
    out.mxfp8_sum_buffers = t.mxfp8_sum_buffers() as u32;
    out.w4a8_pass_in = t.w4a8_pass_in() as u32;
    out.w4a8_buffers = t.w4a8_buffers() as u32;
    out.ddr_pad_bytes = t.ddr_pad_bytes();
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
