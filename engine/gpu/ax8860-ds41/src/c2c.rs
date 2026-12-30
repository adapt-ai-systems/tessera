//! AX8860P NeuLink C2C topology parser and symbol binder.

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
pub(crate) const NLSM_USER_FIRST: u32 = 0x80;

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

#[derive(Clone, Debug)]
pub(crate) struct PoolWindow {
    pub hop: Option<u32>,
    pub base: u64,
    pub size: u64,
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
                        _ => next,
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
                let _ = (lower, off);
                self.pool_windows.push(PoolWindow {
                    hop,
                    base,
                    size: hexes.get(1).copied().unwrap_or(0),
                    raw_line: trimmed.into(),
                });
            }
        }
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
pub(crate) struct RankInfo {
    pub rank: u8,
    pub chip_id: u32,
    pub buf0_phy: u64,
    pub buf1_phy: u64,
    pub sig_phy: u64,
}

#[cfg(feature = "ax8860")]
pub(crate) fn map_remote_phy(
    ctx: &tessera_ax8860::qwen4::doorbell::Context,
    peer_chip: u32,
    peer_local_phy: u64,
    size: u64,
    is_signal: bool,
    remotes: &mut Vec<tessera_ax8860::qwen4::doorbell::RemoteMap>,
) -> Result<u64, String> {
    if is_signal {
        let slot_off = peer_local_phy.saturating_sub(NLSM_PHYS_BASE);
        let rm = ctx
            .mmap_remote(peer_chip, NLSM_PHYS_BASE, size.max(4096))
            .map_err(|e| e.to_string())?;
        let addr = rm.mapped_phy() + slot_off;
        remotes.push(rm);
        return Ok(addr);
    }
    let rm = ctx
        .mmap_remote(peer_chip, peer_local_phy, size)
        .map_err(|e| e.to_string())?;
    let addr = rm.mapped_phy();
    remotes.push(rm);
    Ok(addr)
}
