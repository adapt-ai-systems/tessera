//! Measured AX8860P hardware constants and LPDDR5X stride guard.

/// Runtime-adjustable AX8860P silicon profile from hardware probes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HwProfile {
    pub ddr_channels: u32,
    pub ddr_granule_bytes: usize,
    pub ddr_align_bytes: usize,
    pub ddr_pad_bytes: usize,
    pub ddr_peak_gbps: f64,
    pub ocm_spill_fixed_us: f64,
    pub ocm_spill_us_per_kb: f64,
    pub c2c_noop_us: f64,
    pub c2c_b1_us: f64,
    pub c2c_bus_gbps: f64,
    pub nvfp4_knee_batch: u32,
}

impl HwProfile {
    /// Measured AX8860P silicon profile across LPDDR5X, OCM, and C2C.
    pub const AX8860P: Self = Self {
        ddr_channels: 8,
        ddr_granule_bytes: 512,
        ddr_align_bytes: 256,
        ddr_pad_bytes: 256,
        ddr_peak_gbps: 192.09,
        ocm_spill_fixed_us: 2.5,
        ocm_spill_us_per_kb: 0.24,
        c2c_noop_us: 11.0,
        c2c_b1_us: 13.0,
        c2c_bus_gbps: 23.0,
        nvfp4_knee_batch: 16,
    };

    /// Full LPDDR5X interleave stripe across all channels.
    pub const fn ddr_stripe(&self) -> usize {
        self.ddr_channels as usize * self.ddr_granule_bytes
    }

    /// Counts distinct LPDDR5X channels hit by `stride` bytes.
    pub const fn active_channels(&self, stride: usize) -> u32 {
        if stride == 0 || self.ddr_channels == 0 || self.ddr_granule_bytes == 0 {
            return 0;
        }
        if stride.is_multiple_of(self.ddr_granule_bytes) {
            let mut a = stride / self.ddr_granule_bytes;
            let mut b = self.ddr_channels as usize;
            while b != 0 {
                (a, b) = (b, a % b);
            }
            (self.ddr_channels as usize / a) as u32
        } else {
            self.ddr_channels
        }
    }

    /// Pads `row_bytes` to avoid LPDDR5X channel aliasing.
    pub const fn pad_stride(&self, row_bytes: usize) -> usize {
        if row_bytes == 0 {
            return 0;
        }
        let align = if self.ddr_align_bytes == 0 {
            1
        } else {
            self.ddr_align_bytes
        };
        let pad = if self.ddr_pad_bytes == 0 {
            align
        } else {
            self.ddr_pad_bytes
        };
        let mut stride = row_bytes.next_multiple_of(align);
        while self.active_channels(stride) < self.ddr_channels {
            stride += pad;
        }
        stride
    }

    /// Estimates OCM code spill reload latency in microseconds.
    pub fn spill_us(&self, code_kb: f64) -> f64 {
        if code_kb <= 0.0 {
            return 0.0;
        }
        self.ocm_spill_fixed_us + self.ocm_spill_us_per_kb * code_kb
    }

    /// Estimates halving-doubling C2C all-reduce latency in microseconds.
    pub fn c2c_us(&self, payload_bytes: usize, ranks: u32) -> f64 {
        if ranks <= 1 {
            return 0.0;
        }
        if payload_bytes == 0 {
            return self.c2c_noop_us;
        }
        let factor = 2.0 * f64::from(ranks - 1) / f64::from(ranks);
        let xfer_us = (payload_bytes as f64) * factor / (self.c2c_bus_gbps * 1e3);
        (self.c2c_noop_us + xfer_us).max(self.c2c_b1_us)
    }
}

impl Default for HwProfile {
    fn default() -> Self {
        Self::AX8860P
    }
}

/// Pads a row stride across all AX8860P LPDDR5X channels.
pub const fn pad_ddr_stride(row_bytes: usize) -> usize {
    HwProfile::AX8860P.pad_stride(row_bytes)
}
