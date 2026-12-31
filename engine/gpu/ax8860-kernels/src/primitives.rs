//! Model-agnostic AX8860P Neutron v7 kernel primitive registry.

/// Functional category of a Neutron v7 kernel primitive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrimitiveCategory {
    Linear,
    Moe,
    Attn,
    Recurrent,
    Norm,
    C2c,
}

macro_rules! define_primitives {
    ($(
        $variant:ident => ($cat:ident, $dir:literal, $file:literal, $path:literal)
    ),* $(,)?) => {
        /// Runnable model-agnostic AX8860P kernel primitive.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Primitive {
            $($variant,)*
        }

        impl Primitive {
            /// All registered runnable primitives.
            pub const ALL: &'static [Self] = &[$(Self::$variant,)*];

            /// Functional category of this primitive.
            pub const fn category(self) -> PrimitiveCategory {
                match self {
                    $(Self::$variant => PrimitiveCategory::$cat,)*
                }
            }

            /// Bare kernel filename used in `run` statements.
            pub const fn file_name(self) -> &'static str {
                match self {
                    $(Self::$variant => $file,)*
                }
            }

            /// Category-prefixed relative path inside `src/`.
            pub const fn path(self) -> &'static str {
                match self {
                    $(Self::$variant => $path,)*
                }
            }

            /// Embedded `.kernel` source text.
            pub const fn source(self) -> &'static str {
                match self {
                    $(Self::$variant => include_str!($path),)*
                }
            }

            /// Looks up a primitive by bare or prefixed name.
            pub fn from_name(name: &str) -> Option<Self> {
                match name {
                    $($file | $path => Some(Self::$variant),)*
                    _ => None,
                }
            }
        }
    };
}

define_primitives! {
    ProductNvfp4 => (Linear, "linear", "product_nvfp4.kernel", "linear/product_nvfp4.kernel"),
    ProductMxfp8 => (Linear, "linear", "product_mxfp8.kernel", "linear/product_mxfp8.kernel"),
    ProductW4a8 => (Linear, "linear", "product_w4a8.kernel", "linear/product_w4a8.kernel"),
    GatedBlockNvfp4 => (Linear, "linear", "gated_block_nvfp4.kernel", "linear/gated_block_nvfp4.kernel"),
    ExpertSlotsNvfp4 => (Moe, "moe", "expert_slots_nvfp4.kernel", "moe/expert_slots_nvfp4.kernel"),
    SplitExpertsNvfp4 => (Moe, "moe", "split_experts_nvfp4.kernel", "moe/split_experts_nvfp4.kernel"),
    FullAttentionBf16 => (Attn, "attn", "full_attention_bf16.kernel", "attn/full_attention_bf16.kernel"),
    SelectedAttentionBf16 => (Attn, "attn", "selected_attention_bf16.kernel", "attn/selected_attention_bf16.kernel"),
    MultiSlotAttentionBf16 => (Attn, "attn", "multi_slot_attention_bf16.kernel", "attn/multi_slot_attention_bf16.kernel"),
    PrefillMlaBf16 => (Attn, "attn", "prefill_mla_bf16.kernel", "attn/prefill_mla_bf16.kernel"),
    AttentionInMxfp8 => (Attn, "attn", "attention_in_mxfp8.kernel", "attn/attention_in_mxfp8.kernel"),
    AttentionOutMxfp8 => (Attn, "attn", "attention_out_mxfp8.kernel", "attn/attention_out_mxfp8.kernel"),
    CausalConvHeadsBf16 => (Recurrent, "recurrent", "causal_conv_heads_bf16.kernel", "recurrent/causal_conv_heads_bf16.kernel"),
    RecurrentStateBf16 => (Recurrent, "recurrent", "recurrent_state_bf16.kernel", "recurrent/recurrent_state_bf16.kernel"),
    RecurrentSolveBf16 => (Recurrent, "recurrent", "recurrent_solve_bf16.kernel", "recurrent/recurrent_solve_bf16.kernel"),
    HyperMixNvfp4 => (Norm, "norm", "hyper_mix_nvfp4.kernel", "norm/hyper_mix_nvfp4.kernel"),
    HyperStepNvfp4 => (Norm, "norm", "hyper_step_nvfp4.kernel", "norm/hyper_step_nvfp4.kernel"),
    ShiftedHyperStep => (Norm, "norm", "shifted_hyper_step.kernel", "norm/shifted_hyper_step.kernel"),
    C2cAllReduceHalving => (C2c, "c2c", "c2c_all_reduce_halving.kernel", "c2c/c2c_all_reduce_halving.kernel"),
}

macro_rules! define_helpers {
    ($(($file:literal, $path:literal)),* $(,)?) => {
        /// All shared helper include filenames.
        pub const HELPER_FILES: &'static [&'static str] = &[$($path,)*];

        fn read_helper(name: &str) -> Option<&'static str> {
            match name {
                $($file | $path => Some(include_str!($path)),)*
                _ => None,
            }
        }
    };
}

define_helpers! {
    ("nvfp4.kernel", "linear/nvfp4.kernel"),
    ("mxfp8.kernel", "linear/mxfp8.kernel"),
    ("experts.kernel", "moe/experts.kernel"),
    ("hyper_mix.kernel", "norm/hyper_mix.kernel"),
    ("c2c_pairs.kernel", "c2c/c2c_pairs.kernel"),
    ("c2c_halving.kernel", "c2c/c2c_halving.kernel"),
}

/// Legacy embedded resident source retained for `tessera-ax8860`.
#[doc(hidden)]
pub const QWEN4_RESIDENT: &str = include_str!("qwen4_resident.kernel");

/// Resolves an included or called kernel source by name.
pub fn read_kernel(name: &str) -> Result<String, String> {
    if let Some(prim) = Primitive::from_name(name) {
        return Ok(prim.source().to_owned());
    }
    if let Some(helper) = read_helper(name) {
        return Ok(helper.to_owned());
    }
    if name == "qwen4_resident.kernel" {
        return Ok(QWEN4_RESIDENT.to_owned());
    }
    Err(format!("unknown AX8860 kernel `{name}`"))
}
