//! Structured resident bundle AST, commands, and runtime tuning knobs.

use crate::primitives::Primitive;
use std::collections::{BTreeMap, HashSet};
use std::fmt;

/// Registered Tessera knob kernel namespace for AX8860P resident bundles.
pub const KNOB_KERNEL: &str = "ax8860_resident";

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// Deterministic 64-bit FNV-1a hasher for cache keys.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HashBuf(u64);

impl HashBuf {
    pub(crate) const fn new() -> Self {
        Self(FNV_OFFSET)
    }

    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(FNV_PRIME);
        }
    }

    pub(crate) fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    pub(crate) fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    pub(crate) fn write_bool(&mut self, v: bool) {
        self.write_bytes(&[u8::from(v)]);
    }

    pub(crate) fn write_str(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        self.write_bytes(s.as_bytes());
    }

    pub(crate) fn write_opt(&mut self, v: Option<u32>) {
        match v {
            Some(x) => {
                self.write_bool(true);
                self.write_u32(x);
            }
            None => self.write_bool(false),
        }
    }

    pub(crate) fn write_opt_usize(&mut self, v: Option<usize>) {
        match v {
            Some(x) => {
                self.write_bool(true);
                self.write_u64(x as u64);
            }
            None => self.write_bool(false),
        }
    }

    pub(crate) const fn finish(self) -> u64 {
        self.0
    }
}

/// Runtime-adjustable tuning knobs for AX8860P resident compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelKnobs {
    pub n_cores: u32,
    pub buffers: u32,
    pub up_buffers: u32,
    pub down_buffers: u32,
    pub c2c_channels: u32,
    pub program_bytes: Option<u32>,
    pub batch_buckets: Vec<u32>,
    pub compressed: bool,
    pub command_group: Option<u32>,
    pub joined: u32,
    pub split_experts_apart: bool,
    pub split_experts_most: u32,
    pub param_buffers: u32,
    pub attn_split_cores: bool,
    pub attn_kv_tile: u32,
    pub attn_q_tile: u32,
    pub attn_slot_buffers: u32,
    pub short_window: u32,
    pub short_selected: u32,
    pub attn_out_buffers: u32,
    pub attn_out_b_buffers: u32,
    pub mxfp8_pass: u32,
    pub attn_out_early: u32,
    pub attn_in_early: u32,
    pub mxfp8_sum_buffers: u32,
    pub w4a8_pass_in: u32,
    pub w4a8_buffers: u32,
    pub ddr_pad_bytes: usize,
    pub tier_exp_lo: Option<usize>,
    pub tier_exp_hi: Option<usize>,
    pub tier_exp_joined: Option<usize>,
    pub tier_exp_overrides: BTreeMap<usize, (usize, usize, usize)>,
    pub prefill_chunk_rows: usize,
    pub resident_refresh_secs: u64,
    pub engram_ram_cache: bool,
    pub engram_cache_mib: Option<usize>,
}

impl Default for KernelKnobs {
    fn default() -> Self {
        let batch_buckets = vec![1, 4, 8, 16];
        let max_batch = batch_buckets.iter().copied().max().unwrap_or(1) as usize;
        Self {
            n_cores: 4,
            buffers: 4,
            up_buffers: 2,
            down_buffers: 2,
            c2c_channels: 2,
            program_bytes: None,
            batch_buckets,
            compressed: false,
            command_group: None,
            joined: 2,
            split_experts_apart: false,
            split_experts_most: 8,
            param_buffers: 16,
            attn_split_cores: true,
            attn_kv_tile: 128,
            attn_q_tile: 384,
            attn_slot_buffers: 1,
            short_window: 256,
            short_selected: 256,
            attn_out_buffers: 2,
            attn_out_b_buffers: 10,
            mxfp8_pass: 768,
            attn_out_early: 4,
            attn_in_early: 8,
            mxfp8_sum_buffers: 4,
            w4a8_pass_in: 1024,
            w4a8_buffers: 2,
            ddr_pad_bytes: 256,
            tier_exp_lo: None,
            tier_exp_hi: None,
            tier_exp_joined: None,
            tier_exp_overrides: BTreeMap::new(),
            prefill_chunk_rows: max_batch * 128,
            resident_refresh_secs: 20,
            engram_ram_cache: false,
            engram_cache_mib: None,
        }
    }
}

fn valid_split_joined(j: usize) -> bool {
    matches!(j, 1 | 2 | 4 | 5 | 8 | 10 | 20 | 40)
}

macro_rules! apply_knobs {
    ($get:expr, $out:expr; $( $field:ident : $kind:ident ),* $(,)?) => {
        $(
            if let Some(v) = ($get)(stringify!($field)) {
                apply_knobs!(@set $out.$field, $kind, v);
            }
        )*
    };
    (@set $dst:expr, u32, $v:expr) => { $dst = $v as u32; };
    (@set $dst:expr, u64, $v:expr) => { $dst = $v; };
    (@set $dst:expr, usize, $v:expr) => { $dst = $v as usize; };
    (@set $dst:expr, bool, $v:expr) => { $dst = $v != 0; };
    (@set $dst:expr, opt_u32, $v:expr) => { $dst = Some($v as u32); };
    (@set $dst:expr, opt_usize, $v:expr) => { $dst = Some($v as usize); };
}

impl KernelKnobs {
    /// Builds `KernelKnobs` from a standard Tessera knob lookup closure.
    pub fn from_lookup(get: impl Fn(&str) -> Option<u64>) -> Result<Self, String> {
        let mut out = Self::default();
        apply_knobs! {
            get, out;
            n_cores: u32,
            buffers: u32,
            up_buffers: u32,
            down_buffers: u32,
            c2c_channels: u32,
            program_bytes: opt_u32,
            compressed: bool,
            command_group: opt_u32,
            joined: u32,
            split_experts_apart: bool,
            split_experts_most: u32,
            param_buffers: u32,
            attn_split_cores: bool,
            attn_kv_tile: u32,
            attn_q_tile: u32,
            attn_slot_buffers: u32,
            short_window: u32,
            short_selected: u32,
            attn_out_buffers: u32,
            attn_out_b_buffers: u32,
            mxfp8_pass: u32,
            attn_out_early: u32,
            attn_in_early: u32,
            mxfp8_sum_buffers: u32,
            w4a8_pass_in: u32,
            w4a8_buffers: u32,
            ddr_pad_bytes: usize,
            tier_exp_lo: opt_usize,
            tier_exp_hi: opt_usize,
            tier_exp_joined: opt_usize,
            prefill_chunk_rows: usize,
            resident_refresh_secs: u64,
            engram_ram_cache: bool,
            engram_cache_mib: opt_usize,
        }
        out.validate()?;
        Ok(out)
    }

    /// Resolves `(slices_lo, slices_hi, joined)` for a batch tier.
    pub fn split_tier(
        &self,
        batch: u32,
        def_lo: u32,
        def_hi: u32,
        def_joined: u32,
    ) -> (u32, u32, u32) {
        if let Some(&(lo, hi, j)) = self.tier_exp_overrides.get(&(batch as usize)) {
            return (lo as u32, hi as u32, j as u32);
        }
        let lo = self.tier_exp_lo.map_or(def_lo, |v| v as u32);
        let hi = self.tier_exp_hi.map_or(def_hi, |v| v as u32);
        let j = self.tier_exp_joined.map_or(def_joined, |v| v as u32);
        (lo, hi, j)
    }

    /// Validates knob ranges against AX8860P hardware constraints.
    pub fn validate(&self) -> Result<(), String> {
        if self.n_cores != 1 && self.n_cores != 4 {
            return Err(format!("n_cores must be 1 or 4, got {}", self.n_cores));
        }
        if self.buffers == 0 || self.up_buffers == 0 || self.down_buffers == 0 {
            return Err("buffer counts must be positive".into());
        }
        if !(1..=2).contains(&self.c2c_channels) {
            return Err(format!(
                "c2c_channels must be 1 or 2, got {}",
                self.c2c_channels
            ));
        }
        if !matches!(self.joined, 1 | 2 | 4 | 8) {
            return Err(format!(
                "joined must be in [1, 2, 4, 8], got {}",
                self.joined
            ));
        }
        if let Some(bytes) = self.program_bytes
            && bytes == 0
        {
            return Err("program_bytes must be positive".into());
        }
        if let Some(cg) = self.command_group
            && cg == 0
        {
            return Err("command_group must be positive".into());
        }
        if self.batch_buckets.is_empty() || self.batch_buckets.contains(&0) {
            return Err("batch_buckets must contain positive batch sizes".into());
        }
        if !matches!(self.split_experts_most, 1 | 2 | 4 | 8) {
            return Err(format!(
                "split_experts_most must be in [1, 2, 4, 8], got {}",
                self.split_experts_most
            ));
        }
        if self.param_buffers == 0
            || self.attn_out_buffers == 0
            || self.attn_out_b_buffers == 0
            || self.mxfp8_sum_buffers == 0
            || self.w4a8_buffers == 0
        {
            return Err("kernel buffer depths must be positive".into());
        }
        if !matches!(self.attn_kv_tile, 64 | 128) || !matches!(self.attn_q_tile, 128 | 256 | 384) {
            return Err("invalid attention tile knob".into());
        }
        if !matches!(self.attn_slot_buffers, 1 | 2) {
            return Err("attn_slot_buffers must be 1 or 2".into());
        }
        if !matches!(self.mxfp8_pass, 512 | 768) || !matches!(self.w4a8_pass_in, 512 | 1024) {
            return Err("invalid matmul pass width knob".into());
        }
        if self.attn_in_early == 0 {
            return Err("attn_in_early must be positive".into());
        }
        if !self.short_window.is_multiple_of(256) || !self.short_selected.is_multiple_of(256) {
            return Err("short_window and short_selected must be multiples of 256".into());
        }
        if let Some(lo) = self.tier_exp_lo
            && lo == 0
        {
            return Err("tier_exp_lo must be positive".into());
        }
        if let Some(hi) = self.tier_exp_hi
            && hi == 0
        {
            return Err("tier_exp_hi must be positive".into());
        }
        if let Some(j) = self.tier_exp_joined
            && !valid_split_joined(j)
        {
            return Err(format!(
                "tier_exp_joined {j} not in [1, 2, 4, 5, 8, 10, 20]"
            ));
        }
        for (&batch, &(lo, hi, j)) in &self.tier_exp_overrides {
            if batch == 0 || lo == 0 || hi == 0 || !valid_split_joined(j) {
                return Err(format!(
                    "invalid tier_exp_overrides entry {batch}: ({lo}, {hi}, {j})"
                ));
            }
        }
        if self.prefill_chunk_rows == 0 {
            return Err("prefill_chunk_rows must be positive".into());
        }
        if self.resident_refresh_secs == 0 {
            return Err("resident_refresh_secs must be positive".into());
        }
        if let Some(mib) = self.engram_cache_mib
            && mib == 0
        {
            return Err("engram_cache_mib must be positive".into());
        }
        Ok(())
    }

    /// Computes a stable hash of compilation-affecting knobs.
    pub fn knobs_hash(&self) -> u64 {
        let mut h = HashBuf::new();
        h.write_u32(self.n_cores);
        h.write_u32(self.buffers);
        h.write_u32(self.up_buffers);
        h.write_u32(self.down_buffers);
        h.write_u32(self.c2c_channels);
        h.write_opt(self.program_bytes);
        h.write_bool(self.compressed);
        h.write_opt(self.command_group);
        h.write_u32(self.joined);
        h.write_bool(self.split_experts_apart);
        h.write_u32(self.split_experts_most);
        h.write_u32(self.param_buffers);
        h.write_bool(self.attn_split_cores);
        h.write_u32(self.attn_kv_tile);
        h.write_u32(self.attn_q_tile);
        h.write_u32(self.attn_slot_buffers);
        h.write_u32(self.short_window);
        h.write_u32(self.short_selected);
        h.write_u32(self.attn_out_buffers);
        h.write_u32(self.attn_out_b_buffers);
        h.write_u32(self.mxfp8_pass);
        h.write_u32(self.attn_out_early);
        h.write_u32(self.attn_in_early);
        h.write_u32(self.mxfp8_sum_buffers);
        h.write_u32(self.w4a8_pass_in);
        h.write_u32(self.w4a8_buffers);
        h.write_u64(self.ddr_pad_bytes as u64);
        h.write_opt_usize(self.tier_exp_lo);
        h.write_opt_usize(self.tier_exp_hi);
        h.write_opt_usize(self.tier_exp_joined);
        h.write_u64(self.tier_exp_overrides.len() as u64);
        for (&b, &(lo, hi, j)) in &self.tier_exp_overrides {
            h.write_u64(b as u64);
            h.write_u64(lo as u64);
            h.write_u64(hi as u64);
            h.write_u64(j as u64);
        }
        h.write_u64(self.prefill_chunk_rows as u64);
        h.write_u64(self.resident_refresh_secs);
        h.write_bool(self.engram_ram_cache);
        h.write_opt_usize(self.engram_cache_mib);
        h.finish()
    }
}

/// Scalar parameter value bound to a primitive command.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParamValue {
    Int(i64),
    Float(f64),
}

impl From<u32> for ParamValue {
    fn from(v: u32) -> Self {
        Self::Int(i64::from(v))
    }
}

impl From<usize> for ParamValue {
    fn from(v: usize) -> Self {
        Self::Int(v as i64)
    }
}

impl From<i64> for ParamValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<f64> for ParamValue {
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}

impl fmt::Display for ParamValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Int(v) => write!(f, "{v}"),
            Self::Float(v) => {
                if v.fract() == 0.0 {
                    write!(f, "{v:.1}")
                } else {
                    write!(f, "{v}")
                }
            }
        }
    }
}

/// Single command entry inside a `ResidentSpec` bundle.
#[derive(Clone, Debug, PartialEq)]
pub struct CommandSpec {
    pub alias: String,
    pub primitive: Primitive,
    pub params: Vec<(String, ParamValue)>,
}

impl CommandSpec {
    /// Creates an empty command bound to a primitive.
    pub fn new(alias: impl Into<String>, primitive: Primitive) -> Self {
        Self {
            alias: alias.into(),
            primitive,
            params: Vec::new(),
        }
    }

    /// Appends a typed parameter assignment to this command.
    pub fn param(mut self, name: impl Into<String>, value: impl Into<ParamValue>) -> Self {
        self.params.push((name.into(), value.into()));
        self
    }

    /// Appends a parameter when `value` is `Some`.
    pub fn opt_param<T: Into<ParamValue>>(self, name: impl Into<String>, value: Option<T>) -> Self {
        match value {
            Some(v) => self.param(name, v),
            None => self,
        }
    }
}

enum HeaderItem<'a> {
    Kernel(&'a str),
    Cores(u32),
    ProgramBytes(u32),
    Compress(bool),
}

impl fmt::Display for HeaderItem<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Kernel(name) => writeln!(f, "kernel {name}"),
            Self::Cores(n) => writeln!(f, "cores {n}"),
            Self::ProgramBytes(bytes) => writeln!(f, "program_bytes {bytes}"),
            Self::Compress(flag) => writeln!(f, "compress {}", u8::from(flag)),
        }
    }
}

impl fmt::Display for CommandSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "    run {} = \"{}\" (",
            self.alias,
            self.primitive.path()
        )?;
        for (idx, (key, val)) in self.params.iter().enumerate() {
            if idx > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{key} = {val}")?;
        }
        writeln!(f, ")")
    }
}

/// Structured AST for an OCM-resident multi-command kernel bundle.
#[derive(Clone, Debug, PartialEq)]
pub struct ResidentSpec {
    pub name: String,
    pub knobs: KernelKnobs,
    pub commands: Vec<CommandSpec>,
}

fn valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

impl ResidentSpec {
    /// Creates an empty resident specification with the given knobs.
    pub fn new(name: impl Into<String>, knobs: KernelKnobs) -> Self {
        Self {
            name: name.into(),
            knobs,
            commands: Vec::new(),
        }
    }

    /// Appends one command descriptor to the resident block.
    pub fn push(&mut self, cmd: CommandSpec) -> &mut Self {
        self.commands.push(cmd);
        self
    }

    /// Validates identifiers, command uniqueness, and hardware knobs.
    pub fn validate(&self) -> Result<(), String> {
        if !valid_ident(&self.name) {
            return Err(format!("invalid resident kernel name `{}`", self.name));
        }
        self.knobs.validate()?;
        if self.commands.is_empty() {
            return Err("resident spec must contain at least one command".into());
        }
        let mut seen = HashSet::with_capacity(self.commands.len());
        for cmd in &self.commands {
            if !valid_ident(&cmd.alias) {
                return Err(format!("invalid command alias `{}`", cmd.alias));
            }
            if !seen.insert(cmd.alias.as_str()) {
                return Err(format!("duplicate command alias `{}`", cmd.alias));
            }
            let mut param_names = HashSet::with_capacity(cmd.params.len());
            for (k, _) in &cmd.params {
                if !valid_ident(k) {
                    return Err(format!("invalid parameter name `{k}` in `{}`", cmd.alias));
                }
                if !param_names.insert(k.as_str()) {
                    return Err(format!("duplicate parameter `{k}` in `{}`", cmd.alias));
                }
            }
        }
        Ok(())
    }

    /// Renders this structured AST into `open-ax8860-tinyc` source text.
    pub fn render(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for ResidentSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", HeaderItem::Kernel(&self.name))?;
        write!(f, "{}", HeaderItem::Cores(self.knobs.n_cores))?;
        if let Some(bytes) = self.knobs.program_bytes {
            write!(f, "{}", HeaderItem::ProgramBytes(bytes))?;
        }
        write!(f, "{}", HeaderItem::Compress(self.knobs.compressed))?;
        writeln!(f, "resident {{")?;
        for cmd in &self.commands {
            write!(f, "{cmd}")?;
        }
        writeln!(f, "}}")
    }
}
