//! Embedded Neutron v7 model kernel sources for AX8860P.

/// Top-level Qwen4 resident kernel source.
pub const QWEN4_RESIDENT: &str = include_str!("qwen4_resident.kernel");
/// Top-level GLM-5.3 resident kernel source.
pub const GLM53_RESIDENT: &str = include_str!("glm53_resident.kernel");
/// Top-level GLM-5.3 resident C2C kernel source.
pub const GLM53_RESIDENT_C2C: &str = include_str!("glm53_resident_c2c.kernel");

/// Resolves an included or called kernel file by name.
pub fn read_kernel(name: &str) -> Result<String, String> {
    let text = match name {
        "qwen4_resident.kernel" => QWEN4_RESIDENT,
        "glm53_resident.kernel" => GLM53_RESIDENT,
        "glm53_resident_c2c.kernel" => GLM53_RESIDENT_C2C,
        "c2c_all_reduce_halving.kernel" => include_str!("c2c_all_reduce_halving.kernel"),
        "c2c_pairs.kernel" => include_str!("c2c_pairs.kernel"),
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
