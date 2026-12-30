//! Bundled AX8860P model kernel sources.

mod c2c;
mod ds41;

/// Qwen4 resident doorbell kernel source.
pub const QWEN4_RESIDENT: &str = include_str!("qwen4_resident.kernel");
/// DeepSeek-V4.1-Flash single-chip turbo resident kernel source.
pub const DS41_TURBO: &str = ds41::DS41_TURBO;
/// DeepSeek-V4.1-Flash 4-chip C2C turbo resident kernel source.
pub const DS41_TURBO_C2C: &str = ds41::DS41_TURBO_C2C;

/// Resolves an included or called kernel file by name.
pub fn read_kernel(name: &str) -> Result<String, String> {
    if let Some(text) = ds41::read_ds41(name).or_else(|| c2c::read_c2c(name)) {
        return Ok(text.to_owned());
    }
    let text = match name {
        "qwen4_resident.kernel" => QWEN4_RESIDENT,
        "expert_slots_nvfp4.kernel" => include_str!("expert_slots_nvfp4.kernel"),
        "hyper_mix_nvfp4.kernel" => include_str!("hyper_mix_nvfp4.kernel"),
        "hyper_step_nvfp4.kernel" => include_str!("hyper_step_nvfp4.kernel"),
        "product_nvfp4.kernel" => include_str!("product_nvfp4.kernel"),
        "causal_conv_heads_bf16.kernel" => include_str!("causal_conv_heads_bf16.kernel"),
        "recurrent_state_bf16.kernel" => include_str!("recurrent_state_bf16.kernel"),
        "recurrent_solve_bf16.kernel" => include_str!("recurrent_solve_bf16.kernel"),
        "full_attention_bf16.kernel" => include_str!("full_attention_bf16.kernel"),
        "gated_block_nvfp4.kernel" => include_str!("gated_block_nvfp4.kernel"),
        "nvfp4.kernel" => include_str!("nvfp4.kernel"),
        "experts.kernel" => include_str!("experts.kernel"),
        "hyper_mix.kernel" => include_str!("hyper_mix.kernel"),
        other => return Err(format!("unknown AX8860 kernel `{other}`")),
    };
    Ok(text.to_owned())
}
