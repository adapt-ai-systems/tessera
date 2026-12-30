//! Binary streaming and host-embed protocol for 4-chip GLM-5.3 NVFP4.

use std::io::{Read, Write};

pub const STREAM_MAGIC: [u8; 4] = *b"G53S";

pub const MSG_CONFIG: u8 = 1;
pub(crate) const MSG_NVFP4_SLAB: u8 = 2;
pub(crate) const MSG_CPU_F32: u8 = 3;
pub(crate) const MSG_CPU_BF16: u8 = 4;
pub const MSG_PHY_MANIFEST: u8 = 5;
pub const MSG_WEIGHTS_DONE: u8 = 6;
pub const MSG_EMBED_REQ: u8 = 7;
pub const MSG_EMBED_RESP: u8 = 8;
pub const MSG_STEP_REQ: u8 = 9;
pub const MSG_STEP_RESP: u8 = 10;
pub const MSG_SHUTDOWN: u8 = 11;
pub const MSG_RESET: u8 = 12;
pub const MSG_READY: u8 = 13;
pub(crate) const MSG_ERROR: u8 = 14;

/// Identifies every TP=4 NVFP4 tensor slab streamed to a.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlabKind {
    Qa = 1,
    Kva = 2,
    Qb = 3,
    OProj = 4,
    IdxWq = 5,
    DenseGate = 6,
    DenseUp = 7,
    DenseDown = 8,
    ExpertGate = 9,
    ExpertUp = 10,
    ExpertDown = 11,
    LmHeadChunk = 12,
}

impl SlabKind {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            1 => Ok(Self::Qa),
            2 => Ok(Self::Kva),
            3 => Ok(Self::Qb),
            4 => Ok(Self::OProj),
            5 => Ok(Self::IdxWq),
            6 => Ok(Self::DenseGate),
            7 => Ok(Self::DenseUp),
            8 => Ok(Self::DenseDown),
            9 => Ok(Self::ExpertGate),
            10 => Ok(Self::ExpertUp),
            11 => Ok(Self::ExpertDown),
            12 => Ok(Self::LmHeadChunk),
            other => Err(format!("unknown SlabKind {other}")),
        }
    }
}

/// Identifies every small CPU-resident tensor streamed to a chip rank.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuTensorKind {
    InputNorm = 1,
    QNorm = 2,
    KvNorm = 3,
    PostAttnNorm = 4,
    KvB = 5,
    IdxWk = 6,
    IdxKNorm = 7,
    IdxKBias = 8,
    IdxWeights = 9,
    RouterW = 10,
    RouterBias = 11,
    FinalNorm = 12,
}

impl CpuTensorKind {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            1 => Ok(Self::InputNorm),
            2 => Ok(Self::QNorm),
            3 => Ok(Self::KvNorm),
            4 => Ok(Self::PostAttnNorm),
            5 => Ok(Self::KvB),
            6 => Ok(Self::IdxWk),
            7 => Ok(Self::IdxKNorm),
            8 => Ok(Self::IdxKBias),
            9 => Ok(Self::IdxWeights),
            10 => Ok(Self::RouterW),
            11 => Ok(Self::RouterBias),
            12 => Ok(Self::FinalNorm),
            other => Err(format!("unknown CpuTensorKind {other}")),
        }
    }
}

/// Physical address record exported from host `axclrtMalloc` + `axclrtMemGetDevAddr`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhyProjDesc {
    pub phy_w: u64,
    pub phy_s: u64,
    pub phy_f: u64,
}

/// Wire helpers for length-prefixed framing.
pub fn write_u8(wr: &mut impl Write, v: u8) -> Result<(), String> {
    wr.write_all(&[v]).map_err(|e| e.to_string())
}

pub fn read_u8(rd: &mut impl Read) -> Result<u8, String> {
    let mut b = [0u8; 1];
    rd.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0])
}

pub(crate) fn write_u16(wr: &mut impl Write, v: u16) -> Result<(), String> {
    wr.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

pub fn read_u16(rd: &mut impl Read) -> Result<u16, String> {
    let mut b = [0u8; 2];
    rd.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u16::from_le_bytes(b))
}

pub fn write_u32(wr: &mut impl Write, v: u32) -> Result<(), String> {
    wr.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

pub fn read_u32(rd: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    rd.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

pub fn write_u64(wr: &mut impl Write, v: u64) -> Result<(), String> {
    wr.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

pub fn read_u64(rd: &mut impl Read) -> Result<u64, String> {
    let mut b = [0u8; 8];
    rd.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}

pub fn write_f32(wr: &mut impl Write, v: f32) -> Result<(), String> {
    wr.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

pub fn read_f32(rd: &mut impl Read) -> Result<f32, String> {
    let mut b = [0u8; 4];
    rd.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f32::from_le_bytes(b))
}

pub fn write_bytes(wr: &mut impl Write, data: &[u8]) -> Result<(), String> {
    write_u64(wr, data.len() as u64)?;
    wr.write_all(data).map_err(|e| e.to_string())
}

pub fn read_bytes(rd: &mut impl Read) -> Result<Vec<u8>, String> {
    let n = usize::try_from(read_u64(rd)?).map_err(|e| format!("frame len: {e}"))?;
    let mut out = vec![0u8; n];
    rd.read_exact(&mut out)
        .map_err(|e| format!("read_bytes({n}): {e}"))?;
    Ok(out)
}

/// Writes one NVFP4 slab push message.
pub fn write_nvfp4_slab(
    wr: &mut impl Write,
    kind: SlabKind,
    layer: u16,
    sub_idx: u16,
    gs: f32,
    w: &[u8],
    s: &[u8],
) -> Result<(), String> {
    write_u8(wr, MSG_NVFP4_SLAB)?;
    write_u8(wr, kind as u8)?;
    write_u16(wr, layer)?;
    write_u16(wr, sub_idx)?;
    write_f32(wr, gs)?;
    write_bytes(wr, w)?;
    write_bytes(wr, s)
}

fn write_cpu_raw(
    wr: &mut impl Write,
    op: u8,
    kind: CpuTensorKind,
    layer: u16,
    bytes: &[u8],
) -> Result<(), String> {
    write_u8(wr, op)?;
    write_u8(wr, kind as u8)?;
    write_u16(wr, layer)?;
    write_bytes(wr, bytes)
}

/// Writes one CPU F32 tensor message.
pub fn write_cpu_f32(
    wr: &mut impl Write,
    kind: CpuTensorKind,
    layer: u16,
    vals: &[f32],
) -> Result<(), String> {
    let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
    write_cpu_raw(wr, MSG_CPU_F32, kind, layer, bytes)
}

/// Writes one CPU BF16 tensor message.
pub fn write_cpu_bf16(
    wr: &mut impl Write,
    kind: CpuTensorKind,
    layer: u16,
    vals: &[u16],
) -> Result<(), String> {
    let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 2) };
    write_cpu_raw(wr, MSG_CPU_BF16, kind, layer, bytes)
}

/// Encodes a `PhyProjDesc` into 24 little-endian bytes.
pub fn encode_phy_proj(out: &mut Vec<u8>, p: PhyProjDesc) {
    out.extend_from_slice(&p.phy_w.to_le_bytes());
    out.extend_from_slice(&p.phy_s.to_le_bytes());
    out.extend_from_slice(&p.phy_f.to_le_bytes());
}

/// Decodes a `PhyProjDesc` from a reader.
pub(crate) fn decode_phy_proj(rd: &mut impl Read) -> Result<PhyProjDesc, String> {
    Ok(PhyProjDesc {
        phy_w: read_u64(rd)?,
        phy_s: read_u64(rd)?,
        phy_f: read_u64(rd)?,
    })
}

/// Encodes a `[MSG_ERROR, u32_len, utf8...]` frame.
pub fn encode_error(msg: &str) -> Vec<u8> {
    let b = msg.as_bytes();
    let mut out = Vec::with_capacity(5 + b.len());
    out.push(MSG_ERROR);
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
    out
}

/// Decodes a `MSG_ERROR` payload if `pkt` begins with `MSG_ERROR`.
pub fn decode_error(pkt: &[u8]) -> Option<String> {
    if pkt.first().copied() != Some(MSG_ERROR) {
        return None;
    }
    if pkt.len() < 5 {
        return Some("worker error (truncated)".into());
    }
    let n = u32::from_le_bytes(pkt[1..5].try_into().unwrap()) as usize;
    let end = (5 + n).min(pkt.len());
    Some(String::from_utf8_lossy(&pkt[5..end]).into_owned())
}

/// Best-effort append of one diagnostic line to a local.
pub fn append_log_file(path: &str, line: &str) {
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = writeln!(f, "{line}");
    }
}
