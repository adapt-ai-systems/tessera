//! Pure-OSS Qwen4-35B-A3B NVFP4 + DFlash2 resident engine.

#[cfg(target_arch = "aarch64")]
mod attend_neon;
pub mod bpe;
pub mod dflash;
#[cfg(feature = "ax8860")]
mod dflash_run;
pub mod doorbell;
#[cfg(feature = "ax8860")]
mod gdn;
pub mod gguf;
#[cfg(feature = "ax8860")]
mod loader;
pub mod math;
#[cfg(target_arch = "aarch64")]
mod neon;
pub mod pool;
#[cfg(feature = "ax8860")]
mod qsa;
pub mod target;
mod weights;

#[cfg(test)]
mod doorbell_test;
#[cfg(test)]
mod math_test;
