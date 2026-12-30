//! Four-chip AX8860P resident C2C runner for GLM-5.3 NVFP4.

#![cfg_attr(not(feature = "ax8860"), allow(dead_code))]

pub mod axcl;
pub mod c2c;
pub mod comm;
pub mod config;
pub mod doorbell;
pub mod http;
pub mod ops;
pub mod pack;
pub mod protocol;
pub mod runner;
pub mod st;
pub mod streamer;
pub mod tokenizer;
pub mod weights;

#[cfg(test)]
mod doorbell_test;
#[cfg(test)]
mod ops_test;
#[cfg(test)]
mod streamer_test;
#[cfg(test)]
mod tokenizer_test;
