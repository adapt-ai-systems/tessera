//! Shared AX8860P runtime, CMM, C2C ring, AXCL bridge, and packers.

pub mod arch;
pub mod axcl;
pub mod bridge;
pub mod c2c;
pub mod cmm;
pub mod doorbell;
pub mod driver;
pub mod pack;

#[cfg(test)]
mod arch_test;
#[cfg(test)]
mod bridge_test;
#[cfg(test)]
mod c2c_test;
#[cfg(test)]
mod driver_test;
#[cfg(test)]
mod pack_test;
