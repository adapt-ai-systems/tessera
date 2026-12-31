//! Host-to-worker binary protocol for on-chip DS4.1-Flash turbo execution.

use super::doorbell::{DS41_ENGRAM_IN, DS41_HIDDEN};
use super::tune::Ds41Tune;
use crate::c2c::RankInfo;
use std::fmt::Write as _;
use tessera_ax8860::qwen4::gguf::{bf16_to_f32, f32_to_bf16};

pub(crate) const MSG_CONFIG: u8 = 0x01;
pub(crate) const MSG_PHY_MANIFEST: u8 = 0x02;
pub(crate) const MSG_CPU_LAYER: u8 = 0x03;
pub(crate) const MSG_CPU_FINAL: u8 = 0x04;
pub(crate) const MSG_WEIGHTS_DONE: u8 = 0x05;
pub(crate) const MSG_C2C_HELLO: u8 = 0x06;
pub(crate) const MSG_C2C_TABLE: u8 = 0x07;
pub(crate) const MSG_READY: u8 = 0x08;
pub(crate) const MSG_MTP_MANIFEST: u8 = 0x09;
pub(crate) const MSG_MTP_CPU_LAYER: u8 = 0x0a;
pub(crate) const MSG_MTP_CPU_META: u8 = 0x0b;
pub(crate) const MSG_STEP_BATCH_REQ: u8 = 0x10;
pub(crate) const MSG_STEP_BATCH_RESP: u8 = 0x11;
pub(crate) const MSG_RESET_SLOT: u8 = 0x12;
pub(crate) const MSG_MTP_DRAFT_REQ: u8 = 0x13;
pub(crate) const MSG_MTP_MARKOV_REQ: u8 = 0x14;
pub(crate) const MSG_MTP_VERIFY_REQ: u8 = 0x15;
pub(crate) const MSG_MTP_COMMIT: u8 = 0x16;
pub(crate) const MSG_PARK_RESIDENT: u8 = 0x17;
pub(crate) const MSG_ERROR: u8 = 0x1e;
pub(crate) const MSG_SHUTDOWN: u8 = 0x1f;
pub(crate) const OP_ALLREDUCE_BF16: u8 = 0x20;
pub(crate) const OP_BARRIER: u8 = 0x23;

pub const COMM_HOST_INPROC: u8 = 0;
pub const COMM_C2C: u8 = 1;

/// Appends L2 norm and sample floats for debugging.
pub(crate) fn fmt_vec_f32(out: &mut String, tag: &str, v: &[f32]) {
    let mut ss = 0.0f64;
    for &x in v {
        ss += (x as f64) * (x as f64);
    }
    let f = |i: usize| v.get(i).copied().unwrap_or(0.0);
    let _ = writeln!(
        out,
        "[debug-L0] {tag:<12} n={:<5} l2={:.5} first4=[{:.5}, {:.5}, {:.5}, {:.5}]",
        v.len(),
        ss.sqrt(),
        f(0),
        f(1),
        f(2),
        f(3)
    );
}

/// Appends L2 norm and sample BF16 elements.
pub(crate) fn fmt_vec_bf16(out: &mut String, tag: &str, v: &[u16]) {
    let mut ss = 0.0f64;
    for &u in v {
        let x = bf16_to_f32(u) as f64;
        ss += x * x;
    }
    let f = |i: usize| v.get(i).map_or(0.0, |&u| bf16_to_f32(u));
    let _ = writeln!(
        out,
        "[debug-L0] {tag:<12} n={:<5} l2={:.5} first4=[{:.5}, {:.5}, {:.5}, {:.5}]",
        v.len(),
        ss.sqrt(),
        f(0),
        f(1),
        f(2),
        f(3)
    );
}

/// Updates descending top-5 `(token_id, logit)` from BF16 logits.
pub(crate) fn update_top5_bf16(chunk: &[u16], base_id: usize, top: &mut [(u32, f32); 5]) {
    for (i, &u) in chunk.iter().enumerate() {
        let v = bf16_to_f32(u);
        if v <= top[4].1 {
            continue;
        }
        let id = (base_id + i) as u32;
        let mut pos = 4;
        while pos > 0 && v > top[pos - 1].1 {
            top[pos] = top[pos - 1];
            pos -= 1;
        }
        top[pos] = (id, v);
    }
}

/// Per-step millisecond breakdown across all layers for `--profile`.
#[derive(Default)]
pub(crate) struct StepProf {
    pub engram: f64,
    pub hc_attn: f64,
    pub wq_a: f64,
    pub wq_b: f64,
    pub wkv: f64,
    pub comp_idx: f64,
    pub attn_cpu: f64,
    pub wo_ab: f64,
    pub c2c_stop: f64,
    pub c2c_run: f64,
    pub c2c_res: f64,
    pub hc_ffn: f64,
    pub router: f64,
    pub moe_npu: f64,
    pub lm_head: f64,
}

impl StepProf {
    pub fn format(&self, pos: u32, n: usize, b_exec: usize, tot_ms: f64) -> String {
        format!(
            "[profile pos={pos} B={n}/{b_exec}] total={tot_ms:.2}ms | eng={:.2} hcA={:.2} qa={:.2} qb={:.2} kv={:.2} ci={:.2} att={:.2} wo={:.2} | c2c(stop={:.2} run={:.2} res={:.2}) | hcF={:.2} rt={:.2} moe={:.2} lm={:.2}",
            self.engram,
            self.hc_attn,
            self.wq_a,
            self.wq_b,
            self.wkv,
            self.comp_idx,
            self.attn_cpu,
            self.wo_ab,
            self.c2c_stop,
            self.c2c_run,
            self.c2c_res,
            self.hc_ffn,
            self.router,
            self.moe_npu,
            self.lm_head
        )
    }
}

/// Physical CMM addresses of one NVFP4 projection (`w`, `s`, `f`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PhyProj {
    pub w: u64,
    pub s: u64,
    pub f: u64,
}

/// Physical CMM addresses and scales for one layer.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct PhyLayer {
    pub wq_a: PhyProj,
    pub wq_b: PhyProj,
    pub wkv: PhyProj,
    pub wo_a: Vec<PhyProj>,
    pub wo_b: PhyProj,
    pub comp_wkv: Option<PhyProj>,
    pub comp_wgate: Option<PhyProj>,
    pub idx_wq: Option<PhyProj>,
    pub eng_wkv: Vec<PhyProj>,
    pub hc_attn_proj: PhyProj,
    pub hc_ffn_proj: PhyProj,
    pub gate_proj: PhyProj,
    pub shared_gu: PhyProj,
    pub shared_dn: PhyProj,
    pub shared_s_gate: f32,
    pub shared_s_up: f32,
    pub shared_s_down: f32,
    pub exp_gu_w: u64,
    pub exp_gu_s: u64,
    pub exp_dn_w: u64,
    pub exp_dn_s: u64,
    pub exp_s_gate: Vec<f32>,
    pub exp_s_up: Vec<f32>,
    pub exp_s_down: Vec<f32>,
}

/// Complete per-chip physical CMM manifest sent once at startup.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct PhyManifest {
    pub layers: Vec<PhyLayer>,
    pub lm_head: Vec<PhyProj>,
}

/// Per-chip physical CMM manifest for 3-layer DSpark MTP.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct PhyMtpManifest {
    pub main_proj: [PhyProj; 3],
    pub layers: Vec<PhyLayer>,
    pub markov_head: Vec<PhyProj>,
}

/// Small CPU-side f32 vectors for one DS4.1-Flash layer.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct CpuLayer {
    pub layer_idx: u32,
    pub hc_attn_fn: Vec<f32>,
    pub hc_attn_base: Vec<f32>,
    pub hc_attn_scale: [f32; 3],
    pub hc_ffn_fn: Vec<f32>,
    pub hc_ffn_base: Vec<f32>,
    pub hc_ffn_scale: [f32; 3],
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub kv_norm: Vec<f32>,
    pub attn_sink: Vec<f32>,
    pub comp_norm: Option<Vec<f32>>,
    pub idx_wp: Option<Vec<f32>>,
    pub idx_wk: Option<Vec<f32>>,
    pub idx_kn: Option<Vec<f32>>,
    pub eng_q: Vec<f32>,
    pub eng_k: Vec<f32>,
    pub gate_w: Vec<f32>,
    pub gate_bias: Vec<f32>,
}

/// Startup configuration sent by host to each worker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TurboConfigMsg {
    pub config_json: String,
    pub max_layers: u32,
    pub max_batch: u32,
    pub max_seq: u32,
    pub bos_guard: bool,
    pub comm_mode: u8,
    pub c2c_channels: u8,
    pub require_1hop: bool,
    pub debug_layer0: bool,
    pub profile: bool,
    pub mtp: bool,
    pub tune: Ds41Tune,
}

/// One active slot's input for a batched token step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SlotStepReq {
    pub slot_id: u32,
    pub pos: u32,
    pub is_bos: bool,
    pub embed: Vec<u16>,
    pub engrams: Vec<Vec<u16>>,
}

/// Cursor reader for little-endian binary messages.
pub(crate) struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub fn u8(&mut self) -> Result<u8, String> {
        let b = *self.buf.get(self.pos).ok_or("unexpected eof (u8)")?;
        self.pos += 1;
        Ok(b)
    }

    pub fn u32(&mut self) -> Result<u32, String> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes(s.try_into().unwrap()))
    }

    pub fn u64(&mut self) -> Result<u64, String> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes(s.try_into().unwrap()))
    }

    pub fn f32(&mut self) -> Result<f32, String> {
        let s = self.take(4)?;
        Ok(f32::from_le_bytes(s.try_into().unwrap()))
    }

    pub fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.buf.len() {
            return Err(format!(
                "unexpected eof ({} + {} > {})",
                self.pos,
                n,
                self.buf.len()
            ));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    pub fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let n = self.u32()? as usize;
        Ok(self.take(n)?.to_vec())
    }

    pub fn f32_vec(&mut self) -> Result<Vec<f32>, String> {
        let n = self.u32()? as usize;
        let raw = self.take(n * 4)?;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(f32::from_le_bytes(
                raw[4 * i..4 * i + 4].try_into().unwrap(),
            ));
        }
        Ok(out)
    }

    pub fn opt_f32_vec(&mut self) -> Result<Option<Vec<f32>>, String> {
        if self.u8()? == 0 {
            Ok(None)
        } else {
            Ok(Some(self.f32_vec()?))
        }
    }

    pub fn u16_fixed(&mut self, n: usize) -> Result<Vec<u16>, String> {
        let raw = self.take(n * 2)?;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
        }
        Ok(out)
    }

    pub fn phy_proj(&mut self) -> Result<PhyProj, String> {
        Ok(PhyProj {
            w: self.u64()?,
            s: self.u64()?,
            f: self.u64()?,
        })
    }

    pub fn opt_phy_proj(&mut self) -> Result<Option<PhyProj>, String> {
        if self.u8()? == 0 {
            Ok(None)
        } else {
            Ok(Some(self.phy_proj()?))
        }
    }
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_bytes(out: &mut Vec<u8>, b: &[u8]) {
    push_u32(out, b.len() as u32);
    out.extend_from_slice(b);
}

fn push_f32_vec(out: &mut Vec<u8>, v: &[f32]) {
    push_u32(out, v.len() as u32);
    for &x in v {
        push_f32(out, x);
    }
}

fn push_opt_f32_vec(out: &mut Vec<u8>, v: Option<&[f32]>) {
    match v {
        None => out.push(0),
        Some(s) => {
            out.push(1);
            push_f32_vec(out, s);
        }
    }
}

fn push_u16_raw(out: &mut Vec<u8>, v: &[u16]) {
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

fn push_phy_proj(out: &mut Vec<u8>, p: PhyProj) {
    push_u64(out, p.w);
    push_u64(out, p.s);
    push_u64(out, p.f);
}

fn push_opt_phy_proj(out: &mut Vec<u8>, p: Option<PhyProj>) {
    match p {
        None => out.push(0),
        Some(x) => {
            out.push(1);
            push_phy_proj(out, x);
        }
    }
}

pub(crate) fn encode_config(m: &TurboConfigMsg) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + m.config_json.len());
    out.push(MSG_CONFIG);
    push_bytes(&mut out, m.config_json.as_bytes());
    push_u32(&mut out, m.max_layers);
    push_u32(&mut out, m.max_batch);
    push_u32(&mut out, m.max_seq);
    out.push(u8::from(m.bos_guard));
    out.push(m.comm_mode);
    out.push(m.c2c_channels);
    out.push(u8::from(m.require_1hop));
    out.push(u8::from(m.debug_layer0));
    out.push(u8::from(m.profile));
    out.push(u8::from(m.mtp));
    m.tune.encode(&mut out);
    out
}

pub(crate) fn decode_config(rd: &mut Reader<'_>) -> Result<TurboConfigMsg, String> {
    let config_json = String::from_utf8(rd.bytes()?).map_err(|e| e.to_string())?;
    Ok(TurboConfigMsg {
        config_json,
        max_layers: rd.u32()?,
        max_batch: rd.u32()?,
        max_seq: rd.u32()?,
        bos_guard: rd.u8()? != 0,
        comm_mode: rd.u8()?,
        c2c_channels: rd.u8()?,
        require_1hop: rd.u8()? != 0,
        debug_layer0: rd.u8()? != 0,
        profile: rd.u8()? != 0,
        mtp: rd.u8()? != 0,
        tune: Ds41Tune::decode(rd)?,
    })
}

pub(crate) fn encode_manifest(m: &PhyManifest) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 * 1024);
    out.push(MSG_PHY_MANIFEST);
    push_u32(&mut out, m.layers.len() as u32);
    for lw in &m.layers {
        push_phy_proj(&mut out, lw.wq_a);
        push_phy_proj(&mut out, lw.wq_b);
        push_phy_proj(&mut out, lw.wkv);
        push_u32(&mut out, lw.wo_a.len() as u32);
        for &p in &lw.wo_a {
            push_phy_proj(&mut out, p);
        }
        push_phy_proj(&mut out, lw.wo_b);
        push_opt_phy_proj(&mut out, lw.comp_wkv);
        push_opt_phy_proj(&mut out, lw.comp_wgate);
        push_opt_phy_proj(&mut out, lw.idx_wq);
        push_u32(&mut out, lw.eng_wkv.len() as u32);
        for &p in &lw.eng_wkv {
            push_phy_proj(&mut out, p);
        }
        push_phy_proj(&mut out, lw.hc_attn_proj);
        push_phy_proj(&mut out, lw.hc_ffn_proj);
        push_phy_proj(&mut out, lw.gate_proj);
        push_phy_proj(&mut out, lw.shared_gu);
        push_phy_proj(&mut out, lw.shared_dn);
        push_f32(&mut out, lw.shared_s_gate);
        push_f32(&mut out, lw.shared_s_up);
        push_f32(&mut out, lw.shared_s_down);
        push_u64(&mut out, lw.exp_gu_w);
        push_u64(&mut out, lw.exp_gu_s);
        push_u64(&mut out, lw.exp_dn_w);
        push_u64(&mut out, lw.exp_dn_s);
        push_f32_vec(&mut out, &lw.exp_s_gate);
        push_f32_vec(&mut out, &lw.exp_s_up);
        push_f32_vec(&mut out, &lw.exp_s_down);
    }
    push_u32(&mut out, m.lm_head.len() as u32);
    for &p in &m.lm_head {
        push_phy_proj(&mut out, p);
    }
    out
}

pub(crate) fn decode_manifest(rd: &mut Reader<'_>) -> Result<PhyManifest, String> {
    let nl = rd.u32()? as usize;
    let mut layers = Vec::with_capacity(nl);
    for _ in 0..nl {
        let wq_a = rd.phy_proj()?;
        let wq_b = rd.phy_proj()?;
        let wkv = rd.phy_proj()?;
        let n_oa = rd.u32()? as usize;
        let mut wo_a = Vec::with_capacity(n_oa);
        for _ in 0..n_oa {
            wo_a.push(rd.phy_proj()?);
        }
        let wo_b = rd.phy_proj()?;
        let comp_wkv = rd.opt_phy_proj()?;
        let comp_wgate = rd.opt_phy_proj()?;
        let idx_wq = rd.opt_phy_proj()?;
        let n_eng = rd.u32()? as usize;
        let mut eng_wkv = Vec::with_capacity(n_eng);
        for _ in 0..n_eng {
            eng_wkv.push(rd.phy_proj()?);
        }
        let hc_attn_proj = rd.phy_proj()?;
        let hc_ffn_proj = rd.phy_proj()?;
        let gate_proj = rd.phy_proj()?;
        let shared_gu = rd.phy_proj()?;
        let shared_dn = rd.phy_proj()?;
        let shared_s_gate = rd.f32()?;
        let shared_s_up = rd.f32()?;
        let shared_s_down = rd.f32()?;
        layers.push(PhyLayer {
            wq_a,
            wq_b,
            wkv,
            wo_a,
            wo_b,
            comp_wkv,
            comp_wgate,
            idx_wq,
            eng_wkv,
            hc_attn_proj,
            hc_ffn_proj,
            gate_proj,
            shared_gu,
            shared_dn,
            shared_s_gate,
            shared_s_up,
            shared_s_down,
            exp_gu_w: rd.u64()?,
            exp_gu_s: rd.u64()?,
            exp_dn_w: rd.u64()?,
            exp_dn_s: rd.u64()?,
            exp_s_gate: rd.f32_vec()?,
            exp_s_up: rd.f32_vec()?,
            exp_s_down: rd.f32_vec()?,
        });
    }
    let n_lm = rd.u32()? as usize;
    let mut lm_head = Vec::with_capacity(n_lm);
    for _ in 0..n_lm {
        lm_head.push(rd.phy_proj()?);
    }
    Ok(PhyManifest { layers, lm_head })
}

pub(crate) fn encode_cpu_layer(c: &CpuLayer) -> Vec<u8> {
    let mut out = Vec::with_capacity(512 * 1024);
    out.push(MSG_CPU_LAYER);
    push_u32(&mut out, c.layer_idx);
    push_f32_vec(&mut out, &c.hc_attn_fn);
    push_f32_vec(&mut out, &c.hc_attn_base);
    for x in c.hc_attn_scale {
        push_f32(&mut out, x);
    }
    push_f32_vec(&mut out, &c.hc_ffn_fn);
    push_f32_vec(&mut out, &c.hc_ffn_base);
    for x in c.hc_ffn_scale {
        push_f32(&mut out, x);
    }
    push_f32_vec(&mut out, &c.attn_norm);
    push_f32_vec(&mut out, &c.ffn_norm);
    push_f32_vec(&mut out, &c.q_norm);
    push_f32_vec(&mut out, &c.kv_norm);
    push_f32_vec(&mut out, &c.attn_sink);
    push_opt_f32_vec(&mut out, c.comp_norm.as_deref());
    push_opt_f32_vec(&mut out, c.idx_wp.as_deref());
    push_opt_f32_vec(&mut out, c.idx_wk.as_deref());
    push_opt_f32_vec(&mut out, c.idx_kn.as_deref());
    push_f32_vec(&mut out, &c.eng_q);
    push_f32_vec(&mut out, &c.eng_k);
    push_f32_vec(&mut out, &c.gate_w);
    push_f32_vec(&mut out, &c.gate_bias);
    out
}

pub(crate) fn decode_cpu_layer(rd: &mut Reader<'_>) -> Result<CpuLayer, String> {
    let layer_idx = rd.u32()?;
    let hc_attn_fn = rd.f32_vec()?;
    let hc_attn_base = rd.f32_vec()?;
    let hc_attn_scale = [rd.f32()?, rd.f32()?, rd.f32()?];
    let hc_ffn_fn = rd.f32_vec()?;
    let hc_ffn_base = rd.f32_vec()?;
    let hc_ffn_scale = [rd.f32()?, rd.f32()?, rd.f32()?];
    Ok(CpuLayer {
        layer_idx,
        hc_attn_fn,
        hc_attn_base,
        hc_attn_scale,
        hc_ffn_fn,
        hc_ffn_base,
        hc_ffn_scale,
        attn_norm: rd.f32_vec()?,
        ffn_norm: rd.f32_vec()?,
        q_norm: rd.f32_vec()?,
        kv_norm: rd.f32_vec()?,
        attn_sink: rd.f32_vec()?,
        comp_norm: rd.opt_f32_vec()?,
        idx_wp: rd.opt_f32_vec()?,
        idx_wk: rd.opt_f32_vec()?,
        idx_kn: rd.opt_f32_vec()?,
        eng_q: rd.f32_vec()?,
        eng_k: rd.f32_vec()?,
        gate_w: rd.f32_vec()?,
        gate_bias: rd.f32_vec()?,
    })
}

pub(crate) fn encode_cpu_final(final_norm: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + final_norm.len() * 4);
    out.push(MSG_CPU_FINAL);
    push_f32_vec(&mut out, final_norm);
    out
}

pub(crate) fn encode_c2c_hello(ring_idx: u8, info: RankInfo) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    out.push(MSG_C2C_HELLO);
    out.push(ring_idx);
    out.push(info.rank);
    push_u32(&mut out, info.chip_id);
    push_u64(&mut out, info.buf0_phy);
    push_u64(&mut out, info.buf1_phy);
    push_u64(&mut out, info.sig_phy);
    out
}

pub(crate) fn decode_c2c_hello(rd: &mut Reader<'_>) -> Result<(u8, RankInfo), String> {
    let ring_idx = rd.u8()?;
    let rank = rd.u8()?;
    let chip_id = rd.u32()?;
    let buf0_phy = rd.u64()?;
    let buf1_phy = rd.u64()?;
    let sig_phy = rd.u64()?;
    Ok((
        ring_idx,
        RankInfo {
            rank,
            chip_id,
            buf0_phy,
            buf1_phy,
            sig_phy,
        },
    ))
}

pub(crate) fn encode_c2c_table(ring_idx: u8, ranks: &[RankInfo]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + ranks.len() * 29);
    out.push(MSG_C2C_TABLE);
    out.push(ring_idx);
    out.push(ranks.len() as u8);
    for r in ranks {
        out.push(r.rank);
        push_u32(&mut out, r.chip_id);
        push_u64(&mut out, r.buf0_phy);
        push_u64(&mut out, r.buf1_phy);
        push_u64(&mut out, r.sig_phy);
    }
    out
}

pub(crate) fn decode_c2c_table(rd: &mut Reader<'_>) -> Result<(u8, Vec<RankInfo>), String> {
    let ring_idx = rd.u8()?;
    let n = rd.u8()? as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(RankInfo {
            rank: rd.u8()?,
            chip_id: rd.u32()?,
            buf0_phy: rd.u64()?,
            buf1_phy: rd.u64()?,
            sig_phy: rd.u64()?,
        });
    }
    Ok((ring_idx, out))
}

pub(crate) fn encode_step_req(reqs: &[SlotStepReq]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + reqs.len() * (DS41_HIDDEN + 2 * DS41_ENGRAM_IN) * 2);
    out.push(MSG_STEP_BATCH_REQ);
    push_u32(&mut out, reqs.len() as u32);
    for r in reqs {
        push_u32(&mut out, r.slot_id);
        push_u32(&mut out, r.pos);
        out.push(u8::from(r.is_bos));
        push_u16_raw(&mut out, &r.embed);
        out.push(r.engrams.len() as u8);
        for eg in &r.engrams {
            push_u16_raw(&mut out, eg);
        }
    }
    out
}

pub(crate) fn decode_step_req(rd: &mut Reader<'_>) -> Result<Vec<SlotStepReq>, String> {
    let n = rd.u32()? as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let slot_id = rd.u32()?;
        let pos = rd.u32()?;
        let is_bos = rd.u8()? != 0;
        let embed = rd.u16_fixed(DS41_HIDDEN)?;
        let n_eng = rd.u8()? as usize;
        let mut engrams = Vec::with_capacity(n_eng);
        for _ in 0..n_eng {
            engrams.push(rd.u16_fixed(DS41_ENGRAM_IN)?);
        }
        out.push(SlotStepReq {
            slot_id,
            pos,
            is_bos,
            embed,
            engrams,
        });
    }
    Ok(out)
}

pub(crate) fn encode_step_resp_log(picks: &[(u32, f32)], log: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 + picks.len() * 8 + log.len());
    out.push(MSG_STEP_BATCH_RESP);
    push_u32(&mut out, picks.len() as u32);
    for &(id, val) in picks {
        push_u32(&mut out, id);
        push_f32(&mut out, val);
    }
    push_bytes(&mut out, log.as_bytes());
    out
}

pub(crate) fn decode_step_resp_log(
    rd: &mut Reader<'_>,
) -> Result<(Vec<(u32, f32)>, String), String> {
    let n = rd.u32()? as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push((rd.u32()?, rd.f32()?));
    }
    let log = if rd.pos < rd.buf.len() {
        String::from_utf8(rd.bytes()?).map_err(|e| e.to_string())?
    } else {
        String::new()
    };
    Ok((out, log))
}

pub(crate) fn encode_reset_slot(slot_id: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(5);
    out.push(MSG_RESET_SLOT);
    push_u32(&mut out, slot_id);
    out
}

/// Installs panic/error forwarding to host over `ch`.
#[cfg(feature = "ax8860")]
pub(crate) fn set_panic_hook(
    ch: &std::sync::Arc<crate::axcl_rt::DeviceWorkerChannel>,
    rank: usize,
) {
    let ch_panic = std::sync::Arc::clone(ch);
    std::panic::set_hook(Box::new(move |info| {
        let msg = format!("[rank {rank}] PANIC: {info}");
        append_log_file("/tmp/ds41_panic.log", &msg);
        append_log_file("/tmp/ds41_worker_err.txt", &msg);
        let _ = ch_panic.send_framed(&encode_error(&msg));
    }));
}

pub(crate) fn encode_error(msg: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(5 + msg.len());
    out.push(MSG_ERROR);
    push_bytes(&mut out, msg.as_bytes());
    out
}

pub(crate) fn decode_error(rd: &mut Reader<'_>) -> Result<String, String> {
    String::from_utf8(rd.bytes()?).map_err(|e| e.to_string())
}

/// Appends one line to a local log file.
pub(crate) fn append_log_file(path: &str, line: &str) {
    use std::io::Write as _;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = writeln!(f, "{line}");
    }
}

/// Reduces `world` raw little-endian BF16 byte slices in host RAM.
pub(crate) fn reduce_bf16_bytes(slices: &[&[u8]], out: &mut [u8]) {
    let n = out.len() / 2;
    let mut acc = vec![0.0f32; n];
    for s in slices {
        for (i, slot) in acc.iter_mut().enumerate() {
            let u = u16::from_le_bytes([s[2 * i], s[2 * i + 1]]);
            *slot += bf16_to_f32(u);
        }
    }
    for (i, &v) in acc.iter().enumerate() {
        let b = f32_to_bf16(v).to_le_bytes();
        out[2 * i] = b[0];
        out[2 * i + 1] = b[1];
    }
}

pub(crate) fn encode_mtp_manifest(m: &PhyMtpManifest) -> Vec<u8> {
    let inner = encode_manifest(&PhyManifest {
        layers: m.layers.clone(),
        lm_head: m.markov_head.clone(),
    });
    let mut out = Vec::with_capacity(inner.len() + 72);
    out.push(MSG_MTP_MANIFEST);
    for &p in &m.main_proj {
        push_phy_proj(&mut out, p);
    }
    out.extend_from_slice(&inner[1..]);
    out
}

pub(crate) fn decode_mtp_manifest(rd: &mut Reader<'_>) -> Result<PhyMtpManifest, String> {
    let main_proj = [rd.phy_proj()?, rd.phy_proj()?, rd.phy_proj()?];
    let inner = decode_manifest(rd)?;
    Ok(PhyMtpManifest {
        main_proj,
        layers: inner.layers,
        markov_head: inner.lm_head,
    })
}

pub(crate) fn encode_mtp_cpu_layer(c: &CpuLayer) -> Vec<u8> {
    let mut out = encode_cpu_layer(c);
    out[0] = MSG_MTP_CPU_LAYER;
    out
}

pub(crate) fn encode_mtp_cpu_meta(main_norm: &[f32], final_norm: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + (main_norm.len() + final_norm.len()) * 4);
    out.push(MSG_MTP_CPU_META);
    push_f32_vec(&mut out, main_norm);
    push_f32_vec(&mut out, final_norm);
    out
}

pub(crate) fn encode_mtp_draft_req(
    slot_id: u32,
    start_pos: u32,
    seed_embed: &[u16],
    noise_embed: &[u16],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 + (seed_embed.len() + noise_embed.len()) * 2);
    out.push(MSG_MTP_DRAFT_REQ);
    push_u32(&mut out, slot_id);
    push_u32(&mut out, start_pos);
    push_u16_raw(&mut out, seed_embed);
    push_u16_raw(&mut out, noise_embed);
    out
}

pub(crate) fn decode_mtp_draft_req(
    rd: &mut Reader<'_>,
) -> Result<(u32, u32, Vec<u16>, Vec<u16>), String> {
    let slot_id = rd.u32()?;
    let start_pos = rd.u32()?;
    let seed = rd.u16_fixed(DS41_HIDDEN)?;
    let noise = rd.u16_fixed(DS41_HIDDEN)?;
    Ok((slot_id, start_pos, seed, noise))
}

pub(crate) fn encode_mtp_markov_req(step_i: u32, markov_embed: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 + markov_embed.len() * 2);
    out.push(MSG_MTP_MARKOV_REQ);
    push_u32(&mut out, step_i);
    push_u32(&mut out, markov_embed.len() as u32);
    push_u16_raw(&mut out, markov_embed);
    out
}

pub(crate) fn decode_mtp_markov_req(rd: &mut Reader<'_>) -> Result<(usize, Vec<u16>), String> {
    let step_i = rd.u32()? as usize;
    let n = rd.u32()? as usize;
    Ok((step_i, rd.u16_fixed(n)?))
}

pub(crate) fn encode_mtp_commit(slot_id: u32, start_pos: u32, n_accepted: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(13);
    out.push(MSG_MTP_COMMIT);
    push_u32(&mut out, slot_id);
    push_u32(&mut out, start_pos);
    push_u32(&mut out, n_accepted);
    out
}

pub(crate) fn decode_mtp_commit(rd: &mut Reader<'_>) -> Result<(usize, usize, usize), String> {
    Ok((rd.u32()? as usize, rd.u32()? as usize, rd.u32()? as usize))
}

#[cfg(feature = "ax8860")]
pub(crate) struct WorkerInit {
    pub(crate) cmsg: TurboConfigMsg,
    pub(crate) manifest: PhyManifest,
    pub(crate) cpu_layers: Vec<CpuLayer>,
    pub(crate) final_norm: Vec<f32>,
    pub(crate) mtp_manifest: Option<PhyMtpManifest>,
    pub(crate) mtp_cpu_layers: Vec<CpuLayer>,
    pub(crate) mtp_main_norm: Vec<f32>,
    pub(crate) mtp_final_norm: Vec<f32>,
}

#[cfg(feature = "ax8860")]
pub(crate) fn recv_worker_init(
    ch: &crate::axcl_rt::DeviceWorkerChannel,
) -> Result<Option<WorkerInit>, String> {
    let mut cfg_msg = None;
    let mut manifest = None;
    let mut cpu_layers: Vec<CpuLayer> = Vec::new();
    let mut final_norm = Vec::new();
    let mut mtp_manifest = None;
    let mut mtp_cpu_layers: Vec<CpuLayer> = Vec::new();
    let mut mtp_main_norm = Vec::new();
    let mut mtp_final_norm = Vec::new();
    loop {
        let frame = ch.recv_framed()?;
        let mut rd = Reader::new(&frame);
        match rd.u8()? {
            MSG_CONFIG => cfg_msg = Some(decode_config(&mut rd)?),
            MSG_PHY_MANIFEST => manifest = Some(decode_manifest(&mut rd)?),
            MSG_CPU_LAYER => cpu_layers.push(decode_cpu_layer(&mut rd)?),
            MSG_CPU_FINAL => final_norm = rd.f32_vec()?,
            MSG_MTP_MANIFEST => mtp_manifest = Some(decode_mtp_manifest(&mut rd)?),
            MSG_MTP_CPU_LAYER => mtp_cpu_layers.push(decode_cpu_layer(&mut rd)?),
            MSG_MTP_CPU_META => {
                mtp_main_norm = rd.f32_vec()?;
                mtp_final_norm = rd.f32_vec()?;
            }
            MSG_WEIGHTS_DONE => break,
            MSG_SHUTDOWN => return Ok(None),
            other => return Err(format!("worker init unexpected opcode {other:#x}")),
        }
    }
    cpu_layers.sort_by_key(|c| c.layer_idx);
    mtp_cpu_layers.sort_by_key(|c| c.layer_idx);
    Ok(Some(WorkerInit {
        cmsg: cfg_msg.ok_or("worker missing MSG_CONFIG")?,
        manifest: manifest.ok_or("worker missing MSG_PHY_MANIFEST")?,
        cpu_layers,
        final_norm,
        mtp_manifest,
        mtp_cpu_layers,
        mtp_main_norm,
        mtp_final_norm,
    }))
}

#[cfg(feature = "ax8860")]
pub(crate) fn host_barrier(ch: &crate::axcl_rt::DeviceWorkerChannel) -> Result<(), String> {
    ch.send_framed(&[OP_BARRIER])?;
    let _ = ch.recv_framed()?;
    Ok(())
}

#[cfg(feature = "ax8860")]
pub(crate) fn host_all_reduce_bf16(
    ch: &crate::axcl_rt::DeviceWorkerChannel,
    buf: &mut [u16],
) -> Result<(), String> {
    let n_el = buf.len();
    let mut msg = Vec::with_capacity(5 + n_el * 2);
    msg.push(OP_ALLREDUCE_BF16);
    msg.extend_from_slice(&(n_el as u32).to_le_bytes());
    for &u in buf.iter() {
        msg.extend_from_slice(&u.to_le_bytes());
    }
    ch.send_framed(&msg)?;
    let resp = ch.recv_framed()?;
    if resp.len() != n_el * 2 {
        return Err(format!("host allreduce len {} != {}", resp.len(), n_el * 2));
    }
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot = u16::from_le_bytes([resp[2 * i], resp[2 * i + 1]]);
    }
    Ok(())
}
