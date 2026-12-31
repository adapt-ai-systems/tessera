//! Structured resident bundle AST, commands, and runtime tuning knobs.

use crate::primitives::Primitive;
use std::collections::HashSet;
use std::fmt;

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
}

impl Default for KernelKnobs {
    fn default() -> Self {
        Self {
            n_cores: 4,
            buffers: 4,
            up_buffers: 2,
            down_buffers: 2,
            c2c_channels: 2,
            program_bytes: None,
            batch_buckets: vec![1, 4, 8, 16],
            compressed: false,
            command_group: None,
            joined: 2,
        }
    }
}

impl KernelKnobs {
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
