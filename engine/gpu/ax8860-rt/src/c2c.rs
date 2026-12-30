//! AX8860P NeuLink C2C topology discovery, map parser, and symbol binder.

use crate::driver::{Driver, RemoteMap};
use ax_tinyc::asm::{ChipAddress, Module};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;

pub const NLSM_PHYS_BASE: u64 = 0x2414_0000;
pub const NLSM_USER_FIRST: u32 = 0x80;
/// Physical 1-hop C2C ring order on 4-chip MaixBlade.
pub const MAIXBLADE_RING_DEVS: [u32; 4] = [0, 1, 3, 2];

const LINK0_WINDOW_BASE: u64 = 0x1_0000_0000;
const LINK1_WINDOW_BASE: u64 = 0x12_0000_0000;

/// Converts a 32-byte aligned address into beat units.
pub fn to_beats(addr: u64, label: &str) -> Result<u64, String> {
    if addr == 0 || (addr & 31) != 0 {
        return Err(format!("{label}: unaligned address {addr:#x}"));
    }
    Ok(addr >> 5)
}

/// Collects unique link symbols, I/O buffer names, and signal names.
pub fn collect_symbols(module: &Module) -> (Vec<ChipAddress>, Vec<String>, Vec<String>) {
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

/// Binds every link channel symbol in `module` using `table`.
pub fn bind_module(module: &Module, table: &HashMap<ChipAddress, u64>) -> Result<Module, String> {
    let mut bound = module.clone();
    let Some(link) = bound.link.as_mut() else {
        return Ok(bound);
    };
    link.bind(|of| table.get(of).copied());
    for (ci, ch) in link.channels.iter().enumerate() {
        for (ii, st) in ch.insts.iter().enumerate() {
            if let Some(h) = &st.address {
                return Err(format!(
                    "unbound link symbol {}@{} at ch{ci}[{ii}]",
                    h.of.name, h.of.chip
                ));
            }
        }
    }
    Ok(bound)
}

/// One C2C pool window parsed from `/proc/ax_proc/c2c_map/pool`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolWindow {
    pub link: Option<u8>,
    pub peer_chip: Option<u32>,
    pub hop: Option<u32>,
    pub base: u64,
    pub size: u64,
    pub off: u64,
    pub kind: String,
    pub raw_line: String,
}

/// One C2C route entry parsed from `/proc/ax_proc/c2c_map/route`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteEntry {
    pub dst_chip: u32,
    pub link: Option<u8>,
    pub hop: Option<u32>,
    pub off: u64,
}

/// Parsed `/proc/ax_proc/c2c_map/{ids,route,pool}` topology view.
#[derive(Clone, Debug, Default)]
pub struct C2cMap {
    pub local_chip_id: Option<u32>,
    pub chip_ids: Vec<u32>,
    pub link_bases: HashMap<u8, u64>,
    pub peer_ddr_base: HashMap<u32, u64>,
    pub peer_reg_base: HashMap<u32, u64>,
    pub routes: Vec<RouteEntry>,
    pub pool_windows: Vec<PoolWindow>,
}

fn parse_hex(tok: &str) -> Option<u64> {
    let s = tok
        .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .strip_prefix("0x")
        .or_else(|| tok.trim().strip_prefix("0X"))?;
    u64::from_str_radix(s, 16).ok()
}

fn parse_kv_u64(line: &str, keys: &[&str]) -> Option<u64> {
    for tok in line.split(|c: char| c.is_whitespace() || c == ',' || c == ';') {
        for &k in keys {
            if let Some(rest) = tok.strip_prefix(k) {
                if let Some(v) = parse_hex(rest) {
                    return Some(v);
                }
                if let Ok(v) = rest
                    .trim_matches(|c: char| !c.is_ascii_digit())
                    .parse::<u64>()
                {
                    return Some(v);
                }
            }
        }
    }
    None
}

fn parse_link_id(line: &str) -> Option<u8> {
    let low = line.to_ascii_lowercase();
    if let Some(v) = parse_kv_u64(&low, &["link=", "link:", "lnk=", "lnk:"]) {
        return u8::try_from(v).ok();
    }
    for tok in low.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(rest) = tok.strip_prefix("link")
            && let Ok(v) = rest.parse::<u8>()
        {
            return Some(v);
        }
    }
    None
}

fn parse_chip_after(line: &str, keys: &[&str]) -> Option<u32> {
    let low = line.to_ascii_lowercase();
    if let Some(v) = parse_kv_u64(&low, keys) {
        return u32::try_from(v).ok();
    }
    let toks: Vec<&str> = low.split_whitespace().collect();
    for w in toks.windows(2) {
        if keys.iter().any(|k| w[0] == k.trim_end_matches(['=', ':']))
            && let Ok(v) = w[1]
                .trim_matches(|c: char| !c.is_ascii_digit())
                .parse::<u32>()
        {
            return Some(v);
        }
    }
    None
}

impl C2cMap {
    /// Reads and parses `/proc/ax_proc/c2c_map` if present.
    pub fn from_dir(dir: &Path) -> Self {
        let rd = |name: &str| fs::read_to_string(dir.join(name)).unwrap_or_default();
        Self::parse(&rd("ids"), &rd("route"), &rd("pool"))
    }

    /// Parses raw text from `ids`, `route`, and `pool` procfs files.
    pub fn parse(ids_txt: &str, route_txt: &str, pool_txt: &str) -> Self {
        let mut m = Self::default();
        for line in ids_txt.lines() {
            let low = line.to_ascii_lowercase();
            let toks: Vec<&str> = low.split_whitespace().collect();
            for (i, &t) in toks.iter().enumerate() {
                if let Some(v) = parse_kv_u64(t, &["local=", "local_id=", "chip_id=", "id="]) {
                    let id = v as u32;
                    if low.contains("local") && m.local_chip_id.is_none() {
                        m.local_chip_id = Some(id);
                    }
                    if !m.chip_ids.contains(&id) {
                        m.chip_ids.push(id);
                    }
                } else if t == "local"
                    && let Some(&next) = toks.get(i + 1)
                    && let Ok(id) = next
                        .trim_matches(|c: char| !c.is_ascii_digit())
                        .parse::<u32>()
                {
                    if m.local_chip_id.is_none() {
                        m.local_chip_id = Some(id);
                    }
                    if !m.chip_ids.contains(&id) {
                        m.chip_ids.push(id);
                    }
                } else if let Some(rest) = t.strip_prefix("chip")
                    && let Ok(id) = rest
                        .trim_matches(|c: char| !c.is_ascii_digit())
                        .parse::<u32>()
                {
                    if low.contains("local") && m.local_chip_id.is_none() {
                        m.local_chip_id = Some(id);
                    }
                    if !m.chip_ids.contains(&id) {
                        m.chip_ids.push(id);
                    }
                } else if t == "chip"
                    && let Some(&next) = toks.get(i + 1)
                    && let Ok(id) = next
                        .trim_matches(|c: char| !c.is_ascii_digit())
                        .parse::<u32>()
                {
                    if low.contains("local") && m.local_chip_id.is_none() {
                        m.local_chip_id = Some(id);
                    }
                    if !m.chip_ids.contains(&id) {
                        m.chip_ids.push(id);
                    }
                }
            }
        }
        for line in route_txt.lines() {
            let low = line.to_ascii_lowercase();
            let dst = parse_chip_after(&low, &["dst=", "dst:", "chip=", "peer=", "target="]);
            let link = parse_link_id(&low);
            let hop = parse_kv_u64(&low, &["hop=", "hop:", "hops="]).map(|v| v as u32);
            let off = parse_kv_u64(&low, &["off=", "offset=", "base=", "win="]).unwrap_or(0);
            if let Some(dst_chip) = dst {
                m.routes.push(RouteEntry {
                    dst_chip,
                    link,
                    hop,
                    off,
                });
            }
        }
        for line in pool_txt.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let low = trimmed.to_ascii_lowercase();
            let hexes: Vec<u64> = trimmed.split_whitespace().filter_map(parse_hex).collect();
            let base = parse_kv_u64(&low, &["base=", "addr=", "phy=", "start="])
                .or_else(|| hexes.first().copied())
                .unwrap_or(0);
            let size = parse_kv_u64(&low, &["size=", "len="])
                .or_else(|| hexes.get(1).copied())
                .unwrap_or(0);
            let off = parse_kv_u64(&low, &["off=", "offset="]).unwrap_or(0);
            let link = parse_link_id(&low);
            let peer_chip = parse_chip_after(&low, &["peer=", "dst=", "chip=", "remote="]);
            let hop = parse_kv_u64(&low, &["hop=", "hops="]).map(|v| v as u32);
            let kind = if low.contains("reg") || low.contains("nlsm") || low.contains("sync") {
                "reg".to_string()
            } else if low.contains("ddr") || low.contains("cmm") || low.contains("mem") {
                "ddr".to_string()
            } else {
                "other".to_string()
            };
            if base != 0 {
                if let Some(l) = link {
                    m.link_bases.entry(l).or_insert(base);
                }
                if let Some(p) = peer_chip {
                    if kind == "reg" {
                        m.peer_reg_base.entry(p).or_insert(base);
                    } else if kind == "ddr" {
                        m.peer_ddr_base.entry(p).or_insert(base);
                    }
                }
                m.pool_windows.push(PoolWindow {
                    link,
                    peer_chip,
                    hop,
                    base,
                    size,
                    off,
                    kind,
                    raw_line: trimmed.to_string(),
                });
            }
        }
        m.link_bases.entry(0).or_insert(LINK0_WINDOW_BASE);
        m.link_bases.entry(1).or_insert(LINK1_WINDOW_BASE);
        m
    }

    /// Computes a static remote address for `peer_chip` if mapped.
    pub fn static_remote_addr(
        &self,
        peer_chip: u32,
        peer_local_phy: u64,
        is_reg: bool,
    ) -> Option<u64> {
        if is_reg {
            if let Some(&reg_base) = self.peer_reg_base.get(&peer_chip) {
                return Some(reg_base + peer_local_phy.saturating_sub(NLSM_PHYS_BASE));
            }
        } else if let Some(&ddr_base) = self.peer_ddr_base.get(&peer_chip) {
            return Some(ddr_base + peer_local_phy);
        }
        let route = self.routes.iter().find(|r| r.dst_chip == peer_chip)?;
        let link = route.link?;
        let base = *self.link_bases.get(&link)?;
        Some(base + route.off + peer_local_phy)
    }

    /// Checks `addr` does not cross a multi-hop window.
    pub fn check_window(
        &self,
        addr: u64,
        require_1hop: bool,
    ) -> Result<Option<&PoolWindow>, String> {
        for w in &self.pool_windows {
            if w.size > 0 && addr >= w.base && addr < w.base.saturating_add(w.size) {
                if require_1hop
                    && let Some(h) = w.hop
                    && h > 1
                {
                    return Err(format!("address {addr:#x} in multi-hop window hop{h}"));
                }
                return Ok(Some(w));
            }
        }
        Ok(None)
    }
}

/// Per-rank physical buffer and signal endpoints exchanged across chips.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankInfo {
    pub rank: u8,
    pub chip_id: u32,
    pub buf0_phy: u64,
    pub buf1_phy: u64,
    pub sig_phy: u64,
}

/// Encodes `RankInfo` into 29 little-endian bytes for IPC exchange.
pub fn encode_rank_info(out: &mut Vec<u8>, r: RankInfo) {
    out.push(r.rank);
    out.extend_from_slice(&r.chip_id.to_le_bytes());
    out.extend_from_slice(&r.buf0_phy.to_le_bytes());
    out.extend_from_slice(&r.buf1_phy.to_le_bytes());
    out.extend_from_slice(&r.sig_phy.to_le_bytes());
}

/// Decodes 29 little-endian bytes into `RankInfo`.
pub fn decode_rank_info(b: &[u8]) -> Result<RankInfo, String> {
    if b.len() < 29 {
        return Err(format!("rank info short: {}", b.len()));
    }
    Ok(RankInfo {
        rank: b[0],
        chip_id: u32::from_le_bytes(b[1..5].try_into().unwrap()),
        buf0_phy: u64::from_le_bytes(b[5..13].try_into().unwrap()),
        buf1_phy: u64::from_le_bytes(b[13..21].try_into().unwrap()),
        sig_phy: u64::from_le_bytes(b[21..29].try_into().unwrap()),
    })
}

/// Cluster topology for 1-chip MaixStation or 4-chip MaixBlade C2C ring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum C2cTopology {
    SingleChip,
    Ring4 {
        rank: u8,
        local_chip_id: u32,
        ring_devs: [u32; 4],
    },
}

/// Generic C2C ring binder supporting 1-chip no-op and 4-chip MaixBlade.
#[derive(Clone, Debug)]
pub struct C2cRing {
    pub topology: C2cTopology,
    pub map: C2cMap,
}

impl C2cRing {
    /// Discovers C2C topology from `c2c_map_dir` for `rank` in `world`.
    pub fn discover(rank: u8, world: u8, c2c_map_dir: &Path) -> Self {
        if world <= 1 {
            return Self {
                topology: C2cTopology::SingleChip,
                map: C2cMap::default(),
            };
        }
        let map = C2cMap::from_dir(c2c_map_dir);
        let local_chip_id = map.local_chip_id.unwrap_or(u32::from(rank));
        Self {
            topology: C2cTopology::Ring4 {
                rank,
                local_chip_id,
                ring_devs: MAIXBLADE_RING_DEVS,
            },
            map,
        }
    }

    pub fn is_single_chip(&self) -> bool {
        matches!(self.topology, C2cTopology::SingleChip)
    }

    pub fn local_chip_id(&self) -> u32 {
        match self.topology {
            C2cTopology::SingleChip => 0,
            C2cTopology::Ring4 { local_chip_id, .. } => local_chip_id,
        }
    }

    /// Resolves peer buffer or signal address via `mmap_remote`.
    pub fn resolve_peer_addr(
        &self,
        drv: &Driver,
        peer_chip: u32,
        peer_local_phy: u64,
        size: u64,
        is_reg: bool,
        remotes: &mut Vec<RemoteMap>,
    ) -> Result<u64, String> {
        let mmap_res = if is_reg {
            let slot_off = peer_local_phy.saturating_sub(NLSM_PHYS_BASE);
            match drv.mmap_remote(peer_chip, NLSM_PHYS_BASE, size.max(4096)) {
                Ok(rm) => {
                    let addr = rm.mapped_phy() + slot_off;
                    remotes.push(rm);
                    Ok(addr)
                }
                Err(e) => Err(e),
            }
        } else {
            match drv.mmap_remote(peer_chip, peer_local_phy, size) {
                Ok(rm) => {
                    let addr = rm.mapped_phy();
                    remotes.push(rm);
                    Ok(addr)
                }
                Err(e) => Err(e),
            }
        };
        if let Ok(addr) = mmap_res {
            let _ = self.map.check_window(addr, false)?;
            return Ok(addr);
        }
        if let Some(addr) = self
            .map
            .static_remote_addr(peer_chip, peer_local_phy, is_reg)
        {
            let _ = self.map.check_window(addr, false)?;
            return Ok(addr);
        }
        Err(format!(
            "cannot map C2C {} for peer_chip={peer_chip} phy={peer_local_phy:#x}: {}",
            if is_reg { "signal" } else { "buffer" },
            mmap_res.unwrap_err()
        ))
    }
}
