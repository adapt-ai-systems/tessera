//! Bundled DeepSeek-V4.1-Flash kernel sources.

pub(crate) const DS41_TURBO: &str = include_str!("ds41_turbo.kernel");
pub(crate) const DS41_TURBO_C2C: &str = include_str!("ds41_turbo_c2c.kernel");

pub(crate) fn read_ds41(name: &str) -> Option<&'static str> {
    Some(match name {
        "ds41_turbo.kernel" => DS41_TURBO,
        "ds41_turbo_c2c.kernel" => DS41_TURBO_C2C,
        "product_mxfp8.kernel" => include_str!("product_mxfp8.kernel"),
        "shifted_hyper_step.kernel" => include_str!("shifted_hyper_step.kernel"),
        "selected_attention_bf16.kernel" => include_str!("selected_attention_bf16.kernel"),
        "ds41_attention_out.kernel" => include_str!("ds41_attention_out.kernel"),
        "ds41_attention_in.kernel" => include_str!("ds41_attention_in.kernel"),
        "split_experts_nvfp4.kernel" => include_str!("split_experts_nvfp4.kernel"),
        "mxfp8.kernel" => include_str!("mxfp8.kernel"),
        _ => return None,
    })
}
