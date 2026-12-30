//! AX8860P CMM buffers, address encoding, and named allocation pool.

use crate::driver::Driver;
use std::collections::HashMap;

/// Full system data synchronization barrier on ARM64.
#[inline(always)]
pub fn dsb_sy() {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

/// Runs ARM64 cache clean or clean-and-invalidate over `[ptr, ptr + len)`.
#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
#[inline]
unsafe fn cache_range(ptr: *const u8, len: usize, clean_only: bool) {
    let mut addr = (ptr as usize) & !63usize;
    let end = (ptr as usize).saturating_add(len);
    while addr < end {
        unsafe {
            if clean_only {
                std::arch::asm!("dc cvac, {0}", in(reg) addr, options(nostack, preserves_flags));
            } else {
                std::arch::asm!("dc civac, {0}", in(reg) addr, options(nostack, preserves_flags));
            }
        }
        addr += 64;
    }
    dsb_sy();
}

/// Encodes a 32-byte aligned physical address into two beat words.
#[inline(always)]
pub fn encode_addr(phy: u64) -> [i32; 2] {
    if phy == 0 {
        return [0, 0];
    }
    debug_assert_eq!(phy & 31, 0, "address {phy:#x} not 32-byte aligned");
    let q = phy >> 5;
    [q as i32, (q >> 32) as i32]
}

/// Owned AX8860P CMM allocation released on drop.
pub struct CmmBuf {
    drv: Driver,
    pub vir: u64,
    pub phy: u64,
    pub size: usize,
    cached: bool,
}

unsafe impl Send for CmmBuf {}
unsafe impl Sync for CmmBuf {}

impl CmmBuf {
    /// Allocates cacheable CMM memory.
    pub fn alloc_cached(drv: &Driver, size: usize) -> Result<Self, String> {
        let alloc_sz = size.max(64);
        let vir = drv.alloc_cmm(alloc_sz, true)?;
        let phy = drv.phys_addr(vir)?;
        Ok(Self {
            drv: drv.clone(),
            vir,
            phy,
            size: alloc_sz,
            cached: true,
        })
    }

    /// Allocates uncached CMM memory.
    pub fn alloc_uncached(drv: &Driver, size: usize) -> Result<Self, String> {
        let alloc_sz = size.max(64);
        let vir = drv.alloc_cmm(alloc_sz, false)?;
        let phy = drv.phys_addr(vir)?;
        Ok(Self {
            drv: drv.clone(),
            vir,
            phy,
            size: alloc_sz,
            cached: false,
        })
    }

    #[inline]
    pub fn is_cached(&self) -> bool {
        self.cached
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.vir as *const u8, self.size) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.vir as *mut u8, self.size) }
    }

    #[inline]
    pub fn as_u16_mut(&mut self, count: usize) -> &mut [u16] {
        debug_assert!(count * 2 <= self.size);
        unsafe { std::slice::from_raw_parts_mut(self.vir as *mut u16, count) }
    }

    #[inline]
    pub fn as_u32_mut(&mut self, count: usize) -> &mut [u32] {
        debug_assert!(count * 4 <= self.size);
        unsafe { std::slice::from_raw_parts_mut(self.vir as *mut u32, count) }
    }

    /// Flushes the full buffer to CMM.
    #[inline]
    pub fn flush(&self) -> Result<(), String> {
        if !self.cached {
            dsb_sy();
            return Ok(());
        }
        self.drv.cache_op(self.vir, self.size, true, false)
    }

    /// Flushes a prefix of `len` bytes using inline ARM64 maintenance.
    #[inline]
    pub fn flush_fast(&self, len: usize) -> Result<(), String> {
        let n = len.min(self.size);
        if !self.cached {
            dsb_sy();
            return Ok(());
        }
        #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
        {
            unsafe { cache_range(self.vir as *const u8, n, true) };
            Ok(())
        }
        #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
        self.drv.cache_op(self.vir, n, true, false)
    }

    /// Invalidates the full buffer from CMM.
    #[inline]
    pub fn invalidate(&self) -> Result<(), String> {
        if !self.cached {
            dsb_sy();
            return Ok(());
        }
        self.drv.cache_op(self.vir, self.size, false, false)
    }

    /// Invalidates a prefix of `len` bytes using inline ARM64 maintenance.
    #[inline]
    pub fn inval_fast(&self, len: usize) -> Result<(), String> {
        let n = len.min(self.size);
        if !self.cached {
            dsb_sy();
            return Ok(());
        }
        #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
        {
            unsafe { cache_range(self.vir as *const u8, n, false) };
            Ok(())
        }
        #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
        self.drv.cache_op(self.vir, n, false, false)
    }
}

impl Drop for CmmBuf {
    fn drop(&mut self) {
        if self.vir != 0 {
            self.drv.free_cmm(self.vir);
            self.vir = 0;
        }
    }
}

/// Writes encoded 64-bit physical addresses and flushes the buffer.
pub fn write_table(buf: &mut CmmBuf, addrs: &[u64]) -> Result<(), String> {
    write_table_uncached(buf, addrs);
    buf.flush()
}

/// Writes encoded physical addresses into an uncached table with barrier.
pub fn write_table_uncached(buf: &mut CmmBuf, addrs: &[u64]) {
    let n_rows = (buf.size / 8).max(addrs.len());
    let words = unsafe { std::slice::from_raw_parts_mut(buf.vir as *mut i32, n_rows * 2) };
    for (i, &phy) in addrs.iter().enumerate() {
        let [lo, hi] = encode_addr(phy);
        words[2 * i] = lo;
        words[2 * i + 1] = hi;
    }
    for i in addrs.len()..n_rows {
        words[2 * i] = 0;
        words[2 * i + 1] = 0;
    }
    dsb_sy();
}

/// Named pool of owned AX8860P CMM allocations.
pub struct CmmPool {
    drv: Driver,
    bufs: HashMap<String, CmmBuf>,
    total_bytes: usize,
}

impl CmmPool {
    pub fn new(drv: &Driver) -> Self {
        Self {
            drv: drv.clone(),
            bufs: HashMap::new(),
            total_bytes: 0,
        }
    }

    pub fn alloc(
        &mut self,
        name: impl Into<String>,
        size: usize,
        cached: bool,
    ) -> Result<&mut CmmBuf, String> {
        let key = name.into();
        let buf = if cached {
            CmmBuf::alloc_cached(&self.drv, size)?
        } else {
            CmmBuf::alloc_uncached(&self.drv, size)?
        };
        self.total_bytes += buf.size;
        if let Some(old) = self.bufs.insert(key.clone(), buf) {
            self.total_bytes = self.total_bytes.saturating_sub(old.size);
        }
        Ok(self.bufs.get_mut(&key).expect("inserted"))
    }

    pub fn get(&self, name: &str) -> Option<&CmmBuf> {
        self.bufs.get(name)
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut CmmBuf> {
        self.bufs.get_mut(name)
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn clear(&mut self) {
        self.bufs.clear();
        self.total_bytes = 0;
    }
}
