//! Model-agnostic AX8860P Neutron v7 kernels and resident compiler.

pub mod arch;
pub mod cache;
pub mod compile;
pub mod hw;
pub mod primitives;
pub mod spec;

pub use arch::{
    DenseFfnSpec, DrafterSpec, FullAttnSpec, MlaProjSpec, ModelArchConfig, MoeSpec, NormSpec,
    RecurrentSpec, SelectedMlaSpec,
};
pub use cache::{CacheKey, DiskCache};
pub use compile::{
    CompiledBundle, ResidencyReport, TINYC_VERSION, compile_primitive, compile_resident,
    peak_code_bytes, verify_residency,
};
pub use hw::{HwProfile, pad_ddr_stride};
pub use primitives::{HELPER_FILES, Primitive, PrimitiveCategory, QWEN4_RESIDENT, read_kernel};
pub use spec::{CommandSpec, KNOB_KERNEL, KernelKnobs, ParamValue, ResidentSpec};
