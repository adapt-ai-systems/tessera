//! DeepSeek-V4.1-Flash 4-chip AX8860P resident C2C runner.

#[cfg_attr(not(feature = "ax8860"), allow(dead_code))]
mod doorbell {
    pub(crate) const DS41_HIDDEN: usize = 5120;
    pub(crate) const DS41_INNER_RAW: usize = 2304;
    pub(crate) const DS41_Q_RANK_RAW: usize = 1280;
    pub(crate) const DS41_Q_RANK_PAD: usize = 1536;
    pub(crate) const DS41_Q_TP4: usize = 8192;
    pub(crate) const DS41_KV_DIM: usize = 512;
    pub(crate) const DS41_O_GRP_IN: usize = 4096;
    pub(crate) const DS41_O_TP4_IN: usize = 2048;
    pub(crate) const DS41_IDX_OUT: usize = 4096;
    pub(crate) const DS41_ENGRAM_IN: usize = 6144;
    pub(crate) const DS41_ENGRAM_CHUNK: usize = 5120;
    pub(crate) const DS41_ENGRAM_CHUNKS: usize = 5;
    pub(crate) const DS41_VOCAB_TP4_RAW: usize = 32_320;
    pub(crate) const DS41_VOCAB_CHUNK: usize = 8192;
    pub(crate) const DS41_VOCAB_CHUNKS: usize = 4;
    pub(crate) const DS41_B1_BATCH: usize = 1;
    pub(crate) const DS41_B2_BATCH: usize = 2;
    pub(crate) const DS41_B4_BATCH: usize = 4;
    pub(crate) const DS41_B8_BATCH: usize = 8;
    pub(crate) const DS41_B16_BATCH: usize = 16;
}

#[cfg_attr(not(feature = "ax8860"), allow(dead_code))]
mod axcl_rt;
#[cfg_attr(not(feature = "ax8860"), allow(dead_code))]
mod c2c;
#[cfg_attr(not(feature = "ax8860"), allow(dead_code))]
mod fast_cpu;
pub mod http_srv;
#[cfg_attr(not(feature = "ax8860"), allow(dead_code))]
mod mtp;
#[cfg(feature = "ax8860")]
mod mtp_worker;
#[cfg_attr(not(feature = "ax8860"), allow(dead_code))]
mod nvfp4_st;
#[cfg_attr(not(feature = "ax8860"), allow(dead_code))]
mod ops;
#[cfg(test)]
mod sim_test;
pub mod tok;
pub mod tune;
#[cfg_attr(not(feature = "ax8860"), allow(dead_code))]
pub mod turbo_doorbell;
#[cfg_attr(not(feature = "ax8860"), allow(dead_code))]
pub mod turbo_host;
#[cfg_attr(not(feature = "ax8860"), allow(dead_code))]
pub mod turbo_proto;
#[cfg(test)]
mod turbo_test;
#[cfg(feature = "ax8860")]
pub mod turbo_worker;
#[cfg_attr(not(feature = "ax8860"), allow(dead_code))]
mod weights;
