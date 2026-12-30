//! AX8860P NeuLink C2C map parser and resident symbol binder.

#[cfg(feature = "ax8860")]
use ax_tinyc::asm::{ChipAddress, Module};
#[cfg(feature = "ax8860")]
use std::collections::BTreeSet;
use std::collections::HashMap;
#[cfg(feature = "ax8860")]
use std::fs;
#[cfg(feature = "ax8860")]
use std::path::Path;

pub(crate) const NLSM_PHYS_BASE: u64 = 0x2414_0000;
/// First user SyncManager signal slot.
pub(crate) const NLSM_USER_FIRST: u32 = 0x80;
pub(crate) const LINK0_WINDOW_BASE: u64 = 0x1_0000_0000;
pub(crate) const LINK1_WINDOW_BASE: u64 = 0x12_0000_0000;

pub(crate) fn to_beats(addr: u64, label: &str) -> Result<u64, String> {
    if addr == 0 || (addr & 31) != 0 {
        return Err(format!(
            "{label}: invalid 32-byte aligned address {addr:#x}"
        ));
    }
    Ok(addr >> 5)
}

#[cfg(feature = "ax8860")]
pub(crate) fn collect_symbols(module: &Module) -> (Vec<ChipAddress>, Vec<String>, Vec<String>) {
    let mut bufs: Vec<String> = module
        .inputs
        .iter()
        .chain(&module.outputs)
        .map(|a| a.name.clone())
        .collect();
    let (mut syms, mut sigs) = (Vec::new(), BTreeSet::new());
    if let Some(link) = &module.link {
        for st in link.channels.iter().flat_map(|c| &c.insts) {
            let Some(half) = &st.address else { continue };
            if !syms.contains(&half.of) {
                syms.push(half.of.clone());
            }
            if !bufs.contains(&half.of.name) {
                sigs.insert(half.of.name.clone());
            }
        }
    }
    bufs.dedup();
    (syms, bufs, sigs.into_iter().collect())
}

#[cfg(feature = "ax8860")]
pub(crate) fn bind_module(
    module: &Module,
    addrs: &HashMap<ChipAddress, u64>,
) -> Result<Module, String> {
    let mut bound = module.clone();
    if let Some(link) = bound.link.as_mut() {
        link.bind(|of| addrs.get(of).copied());
        for st in link.channels.iter().flat_map(|c| &c.insts) {
            if let Some(half) = &st.address {
                return Err(format!(
                    "unbound NeuLink symbol {}@{}",
                    half.of.name, half.of.chip
                ));
            }
        }
    }
    Ok(bound)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PoolWindow {
    pub link: Option<u8>,
    pub peer_chip: Option<u32>,
    pub hop: Option<u32>,
    pub base: u64,
    pub size: u64,
    pub off: u64,
    pub kind: String,
    pub raw_line: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RouteEntry {
    pub dst_chip: u32,
    pub link: Option<u8>,
    pub hop: Option<u32>,
    pub off: u64,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct C2cMap {
    pub local_chip_id: Option<u32>,
    pub chip_ids: Vec<u32>,
    pub link_bases: HashMap<u8, u64>,
    pub peer_ddr_base: HashMap<u32, u64>,
    pub peer_reg_base: HashMap<u32, u64>,
    pub routes: Vec<RouteEntry>,
    pub pool_windows: Vec<PoolWindow>,
}

fn parse_hex(tok: &str) -> Option<u64> {
    let c = tok.trim_matches(|ch: char| !ch.is_ascii_hexdigit() && ch != 'x' && ch != 'X');
    let hex = c.strip_prefix("0x").or_else(|| c.strip_prefix("0X"))?;
    u64::from_str_radix(hex, 16).ok()
}

fn parse_u32(tok: &str) -> Option<u32> {
    let c = tok.trim_matches(|ch: char| !ch.is_ascii_hexdigit() && ch != 'x' && ch != 'X');
    if let Some(hex) = c.strip_prefix("0x").or_else(|| c.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        c.parse::<u32>().ok()
    }
}

fn split_tokens(line: &str) -> Vec<&str> {
    line.split(|c: char| {
        c.is_whitespace() || matches!(c, '=' | ':' | ',' | '[' | ']' | '(' | ')' | '>' | '-')
    })
    .filter(|s| !s.is_empty())
    .collect()
}

fn parse_link_idx(tok: &str, next: Option<&&str>) -> Option<u8> {
    let tl = tok.to_ascii_lowercase();
    let rest = tl.strip_prefix("link")?;
    if rest.is_empty() {
        next.and_then(|s| parse_u32(s))
            .and_then(|v| u8::try_from(v).ok())
    } else {
        rest.parse::<u8>().ok()
    }
}

fn parse_hop_val(tok: &str, next: Option<&&str>) -> Option<u32> {
    let tl = tok.to_ascii_lowercase();
    if let Some(rest) = tl.strip_prefix("hops") {
        let v = if rest.is_empty() {
            next.and_then(|s| parse_u32(s))?
        } else {
            rest.parse().ok()?
        };
        return Some(v.saturating_sub(1));
    }
    let rest = tl.strip_prefix("hop")?;
    if rest.is_empty() {
        next.and_then(|s| parse_u32(s))
    } else {
        rest.parse().ok()
    }
}

impl C2cMap {
    #[cfg(feature = "ax8860")]
    pub(crate) fn from_dir(dir: &Path) -> Self {
        let ids = fs::read_to_string(dir.join("ids")).unwrap_or_default();
        let pool = fs::read_to_string(dir.join("pool")).unwrap_or_default();
        let routes = fs::read_to_string(dir.join("routes")).unwrap_or_default();
        Self::parse(&ids, &pool, &routes)
    }

    pub(crate) fn parse(ids: &str, pool: &str, routes: &str) -> Self {
        let mut info = Self::default();
        for line in ids.lines() {
            let toks = split_tokens(line);
            for (i, &t) in toks.iter().enumerate() {
                let tl = t.to_ascii_lowercase();
                if matches!(tl.as_str(), "local" | "self" | "local_id" | "local_chip") {
                    let next = toks.get(i + 1).copied();
                    let cand = match next.map(str::to_ascii_lowercase).as_deref() {
                        Some("chip" | "id" | "chip_id") => toks.get(i + 2).copied(),
                        Some(_) => next,
                        None => i.checked_sub(1).and_then(|j| toks.get(j)).copied(),
                    };
                    if let Some(v) = cand.and_then(parse_u32) {
                        info.local_chip_id = Some(v);
                    }
                }
                if matches!(tl.as_str(), "chip" | "id" | "chip_id" | "peer")
                    && let Some(v) = toks.get(i + 1).and_then(|s| parse_u32(s))
                    && !info.chip_ids.contains(&v)
                {
                    info.chip_ids.push(v);
                }
            }
        }
        info.parse_routes(routes);
        info.parse_pool(pool);
        info.chip_ids.sort_unstable();
        info
    }

    fn parse_routes(&mut self, text: &str) {
        for line in text.lines() {
            let toks = split_tokens(line);
            let (mut dst, mut link, mut hop, mut off) = (None, None, None, 0u64);
            for (i, &t) in toks.iter().enumerate() {
                let tl = t.to_ascii_lowercase();
                if matches!(tl.as_str(), "dst" | "peer" | "chip" | "remote" | "target")
                    && let Some(v) = toks.get(i + 1).and_then(|s| parse_u32(s))
                {
                    dst = Some(v);
                }
                link = link.or_else(|| parse_link_idx(t, toks.get(i + 1)));
                hop = hop.or_else(|| parse_hop_val(t, toks.get(i + 1)));
                if matches!(tl.as_str(), "off" | "offset")
                    && let Some(v) = toks.get(i + 1).and_then(|s| parse_hex(s))
                {
                    off = v;
                }
            }
            if let Some(dst_chip) = dst {
                if !self.chip_ids.contains(&dst_chip) {
                    self.chip_ids.push(dst_chip);
                }
                self.routes.push(RouteEntry {
                    dst_chip,
                    link,
                    hop,
                    off,
                });
            }
        }
    }

    fn parse_pool(&mut self, text: &str) {
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || !trimmed.contains("0x") {
                continue;
            }
            let (lower, toks) = (trimmed.to_ascii_lowercase(), split_tokens(trimmed));
            let (mut link, mut peer_chip, mut hop, mut off) = (None, None, None, 0u64);
            let mut hexes = Vec::new();
            for (i, &t) in toks.iter().enumerate() {
                let tl = t.to_ascii_lowercase();
                if matches!(
                    tl.as_str(),
                    "peer" | "dst" | "chip" | "remote" | "chip_id" | "target"
                ) && let Some(v) = toks.get(i + 1).and_then(|s| parse_u32(s))
                {
                    peer_chip = Some(v);
                }
                if let Some(l) = parse_link_idx(t, toks.get(i + 1)) {
                    link = Some(l);
                    if let Some(addr) = toks.get(i + 1).and_then(|s| parse_hex(s)) {
                        self.link_bases.entry(l).or_insert(addr);
                    }
                }
                hop = hop.or_else(|| parse_hop_val(t, toks.get(i + 1)));
                if matches!(tl.as_str(), "off" | "offset")
                    && let Some(v) = toks.get(i + 1).and_then(|s| parse_hex(s))
                {
                    off = v;
                }
                if let Some(h) = parse_hex(t) {
                    hexes.push(h);
                }
                if let Some(c) = peer_chip {
                    if matches!(
                        tl.as_str(),
                        "ddr" | "ddr_base" | "mem" | "mem_base" | "win_ddr"
                    ) && let Some(addr) = toks.get(i + 1).and_then(|s| parse_hex(s))
                    {
                        self.peer_ddr_base.entry(c).or_insert(addr);
                    }
                    if matches!(tl.as_str(), "reg" | "reg_base" | "nlsm" | "sig" | "win_reg")
                        && let Some(addr) = toks.get(i + 1).and_then(|s| parse_hex(s))
                    {
                        self.peer_reg_base.entry(c).or_insert(addr);
                    }
                }
            }
            if let Some(&base) = hexes.first() {
                if let Some(l) = link {
                    self.link_bases.entry(l).or_insert(base);
                }
                let kind = if lower.contains("reg") || lower.contains("nlsm") {
                    "reg"
                } else {
                    "ddr"
                };
                self.pool_windows.push(PoolWindow {
                    link,
                    peer_chip,
                    hop,
                    base,
                    size: hexes.get(1).copied().unwrap_or(0),
                    off,
                    kind: kind.into(),
                    raw_line: trimmed.into(),
                });
            }
        }
    }

    pub(crate) fn link_base(&self, link: u8) -> Option<u64> {
        self.link_bases.get(&link).copied().or(match link {
            0 => Some(LINK0_WINDOW_BASE),
            1 => Some(LINK1_WINDOW_BASE),
            _ => None,
        })
    }

    pub(crate) fn egress_addr(
        &self,
        peer_chip: u32,
        peer_local_phy: u64,
        is_signal: bool,
    ) -> Option<u64> {
        if is_signal {
            if let Some(&reg_base) = self.peer_reg_base.get(&peer_chip) {
                return Some(reg_base + peer_local_phy.saturating_sub(NLSM_PHYS_BASE));
            }
        } else if let Some(&ddr_base) = self.peer_ddr_base.get(&peer_chip) {
            return Some(ddr_base + peer_local_phy);
        }
        if let Some(rt) = self
            .routes
            .iter()
            .find(|r| r.dst_chip == peer_chip && r.hop.unwrap_or(0) == 0)
            && let Some(base) = rt.link.and_then(|l| self.link_base(l))
        {
            return Some(base + rt.off + peer_local_phy);
        }
        let want = if is_signal { "reg" } else { "ddr" };
        self.pool_windows
            .iter()
            .find(|w| w.peer_chip == Some(peer_chip) && w.hop.unwrap_or(0) == 0 && w.kind == want)
            .map(|w| w.base + w.off + peer_local_phy)
    }

    pub(crate) fn check_1hop(&self, addr: u64) -> Result<Option<&PoolWindow>, String> {
        for w in &self.pool_windows {
            let in_range = if w.size > 0 {
                addr >= w.base && addr < w.base.saturating_add(w.size)
            } else {
                (addr & !0x0fff_ffff) == (w.base & !0x0fff_ffff)
            };
            if in_range {
                if let Some(h) = w.hop
                    && h > 0
                {
                    return Err(format!(
                        "address {addr:#x} in multi-hop window hop{h}: {}",
                        w.raw_line
                    ));
                }
                return Ok(Some(w));
            }
        }
        Ok(None)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankInfo {
    pub rank: u8,
    pub chip_id: u32,
    pub buf0_phy: u64,
    pub buf1_phy: u64,
    pub sig_phy: u64,
}

#[cfg(all(feature = "ax8860", unix))]
mod rt {
    use std::ffi::CString;
    use std::os::raw::{c_char, c_int, c_void};
    use std::sync::OnceLock;

    type AllocSigFn = unsafe extern "C" fn(*const u64, u32, u16, *mut u32, *mut u64) -> c_int;
    type ClearSigFn = unsafe extern "C" fn(*const u64, u32, u32) -> c_int;
    type RelSigFn = unsafe extern "C" fn(*const u64, u64, u32) -> c_int;
    type MmapRemFn = unsafe extern "C" fn(*const RemoteAddr, *mut u64, *mut u64) -> c_int;
    type MunmapRemFn = unsafe extern "C" fn(*const RemoteAddr, u64) -> c_int;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct RemoteAddr {
        phy: u64,
        size: u64,
        chip_id: u32,
        _pad: u32,
    }

    struct Api {
        alloc_signal: Option<AllocSigFn>,
        clear_signal: Option<ClearSigFn>,
        release_signal: Option<RelSigFn>,
        mmap_remote: Option<MmapRemFn>,
        munmap_remote: Option<MunmapRemFn>,
    }
    unsafe impl Send for Api {}
    unsafe impl Sync for Api {}

    unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Option<T> {
        let cs = CString::new(name).ok()?;
        let p = unsafe { libc::dlsym(h, cs.as_ptr() as *const c_char) };
        if p.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute_copy(&p) })
        }
    }

    fn api() -> Result<&'static Api, String> {
        static API: OnceLock<Result<Api, String>> = OnceLock::new();
        API.get_or_init(|| {
            const PATHS: &[&str] = &[
                "/opt/lib/libax_interpreter.so",
                "/usr/lib/libax_interpreter.so",
                "libax_interpreter.so",
            ];
            let mut handle: *mut c_void = std::ptr::null_mut();
            for p in PATHS {
                if let Ok(cs) = CString::new(*p) {
                    let h = unsafe { libc::dlopen(cs.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
                    if !h.is_null() {
                        handle = h;
                        break;
                    }
                }
            }
            if handle.is_null() {
                return Err("dlopen libax_interpreter.so failed".into());
            }
            unsafe {
                Ok(Api {
                    alloc_signal: sym(handle, "AX_NPU_Alloc_signal"),
                    clear_signal: sym(handle, "AX_NPU_Clear_signal"),
                    release_signal: sym(handle, "AX_NPU_Release_signal"),
                    mmap_remote: sym(handle, "AX_NPU_Mmap_remote"),
                    munmap_remote: sym(handle, "AX_NPU_Munmap_remote"),
                })
            }
        })
        .as_ref()
        .map_err(Clone::clone)
    }

    /// Owned NeuLink signal block released on drop.
    pub(crate) struct SignalBlock {
        attr: u64,
        start_id: u32,
        phy: u64,
        count: u32,
    }

    impl SignalBlock {
        pub(crate) fn alloc(count: u32) -> Result<Self, String> {
            let f = api()?
                .alloc_signal
                .ok_or_else(|| String::from("AX_NPU_Alloc_signal unavailable"))?;
            let (attr, mut start_id, mut phy) = (0u64, 0u32, 0u64);
            let rc = unsafe { f(&attr, count, 0, &mut start_id, &mut phy) };
            if rc != 0 {
                return Err(format!("AX_NPU_Alloc_signal rc={rc}"));
            }
            Ok(Self {
                attr,
                start_id,
                phy,
                count,
            })
        }
        pub(crate) fn start_id(&self) -> u32 {
            self.start_id
        }
        pub(crate) fn phy(&self) -> u64 {
            self.phy
        }
        pub(crate) fn clear(&self) -> Result<(), String> {
            clear_signals(self.start_id, self.count)
        }
    }

    impl Drop for SignalBlock {
        fn drop(&mut self) {
            if let Ok(a) = api()
                && let Some(rel) = a.release_signal
            {
                let _ = unsafe { rel(&self.attr, self.phy, self.count) };
            }
        }
    }

    /// Clears a contiguous range of NeuLink signal slots.
    pub(crate) fn clear_signals(start_id: u32, count: u32) -> Result<(), String> {
        let f = api()?
            .clear_signal
            .ok_or_else(|| String::from("AX_NPU_Clear_signal unavailable"))?;
        let attr = 0u64;
        let rc = unsafe { f(&attr, start_id, count) };
        if rc != 0 {
            return Err(format!("AX_NPU_Clear_signal rc={rc}"));
        }
        Ok(())
    }

    /// Owned C2C remote mapping unmapped on drop.
    pub(crate) struct RemoteMap {
        req: RemoteAddr,
        mapped_phy: u64,
    }

    impl RemoteMap {
        pub(crate) fn map(chip_id: u32, phy: u64, size: u64) -> Result<Self, String> {
            let f = api()?
                .mmap_remote
                .ok_or_else(|| String::from("AX_NPU_Mmap_remote unavailable"))?;
            let req = RemoteAddr {
                phy,
                size: size.max(4096),
                chip_id,
                _pad: 0,
            };
            let (mut mapped_phy, mut mapped_size) = (0u64, 0u64);
            let rc = unsafe { f(&req, &mut mapped_phy, &mut mapped_size) };
            if rc != 0 {
                return Err(format!("AX_NPU_Mmap_remote rc={rc}"));
            }
            Ok(Self { req, mapped_phy })
        }
        pub(crate) fn mapped_phy(&self) -> u64 {
            self.mapped_phy
        }
    }

    impl Drop for RemoteMap {
        fn drop(&mut self) {
            if let Ok(a) = api()
                && let Some(unmap) = a.munmap_remote
            {
                let _ = unsafe { unmap(&self.req, self.mapped_phy) };
            }
        }
    }
}

#[cfg(all(feature = "ax8860", unix))]
pub(crate) use rt::{RemoteMap, SignalBlock, clear_signals};
