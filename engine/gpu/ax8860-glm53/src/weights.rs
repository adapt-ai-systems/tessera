//! GLM-5.3 NVFP4 CMM weight arenas and loaders.

#[cfg(feature = "ax8860")]
use super::axcl::DeviceWorkerChannel;
pub(crate) use super::config::GLM53_SHARED_SLOT;
#[cfg(feature = "ax8860")]
pub(crate) use super::config::Glm53KvCaches;
pub use super::config::{
    EXPERT_DN_S_BYTES, EXPERT_DN_W_BYTES, EXPERT_GU_S_BYTES, EXPERT_GU_W_BYTES,
    GLM53_TOTAL_EXPERT_SLOTS, Glm53Config,
};
#[cfg(feature = "ax8860")]
use super::doorbell::{
    GLM53_DENSE_INNER_PAD, GLM53_DENSE_INNER_RAW, GLM53_EXPERTS, GLM53_HIDDEN, GLM53_KV_A_RAW,
    GLM53_LOCAL_HEADS, GLM53_MOE_INNER, GLM53_NOPE, GLM53_O_TP4_IN, GLM53_Q_A_KV_A_PAD,
    GLM53_Q_LATENT, GLM53_Q_TP4, GLM53_ROPE, GLM53_V_HEAD_DIM, GLM53_VOCAB_CHUNK,
    GLM53_VOCAB_CHUNKS, GLM53_VOCAB_TP4_RAW,
};
#[cfg(feature = "ax8860")]
use super::protocol::{
    CpuTensorKind, MSG_CONFIG, MSG_CPU_BF16, MSG_CPU_F32, MSG_NVFP4_SLAB, MSG_PHY_MANIFEST,
    MSG_WEIGHTS_DONE, PhyProjDesc, STREAM_MAGIC, SlabKind, decode_phy_proj, read_bytes, read_f32,
    read_u8, read_u16, read_u64,
};
#[cfg(feature = "ax8860")]
use crate::st::StDir;
#[cfg(feature = "ax8860")]
use std::io::{Cursor, Read};
#[cfg(feature = "ax8860")]
use tessera_ax8860::gpukit::Context;
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::doorbell::CmmBuf;
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::gguf::f32_to_bf16;

/// CMM backing for an NPU weight slab: either locally.
#[cfg(feature = "ax8860")]
pub(crate) enum PhyBuf {
    Owned(CmmBuf),
    External { phy: u64 },
}

#[cfg(feature = "ax8860")]
impl PhyBuf {
    #[inline]
    pub fn phy(&self) -> u64 {
        match self {
            Self::Owned(b) => b.phy,
            Self::External { phy } => *phy,
        }
    }

    fn as_owned_mut(&mut self) -> Result<&mut CmmBuf, String> {
        match self {
            Self::Owned(b) => Ok(b),
            Self::External { .. } => Err("cannot mutate external host-HDMA CMM buffer".into()),
        }
    }
}

#[cfg(feature = "ax8860")]
pub(crate) struct Nvfp4Proj {
    pub w: PhyBuf,
    pub s: PhyBuf,
    pub f: PhyBuf,
}

#[cfg(feature = "ax8860")]
impl Nvfp4Proj {
    pub fn alloc_zero(ctx: &Context, pad_rows: usize, pad_k: usize) -> Result<Self, String> {
        let mut w = CmmBuf::alloc_cached(ctx, pad_rows * (pad_k / 2))?;
        let mut s = CmmBuf::alloc_cached(ctx, pad_rows * (pad_k.next_multiple_of(512) / 16))?;
        let mut f = CmmBuf::alloc_cached(ctx, pad_rows * 2)?;
        w.as_mut_slice().fill(0);
        s.as_mut_slice().fill(0);
        f.as_mut_slice().fill(0);
        Ok(Self {
            w: PhyBuf::Owned(w),
            s: PhyBuf::Owned(s),
            f: PhyBuf::Owned(f),
        })
    }

    pub fn from_external(p: PhyProjDesc) -> Self {
        Self {
            w: PhyBuf::External { phy: p.phy_w },
            s: PhyBuf::External { phy: p.phy_s },
            f: PhyBuf::External { phy: p.phy_f },
        }
    }

    pub fn write_rows(
        &mut self,
        row_off: usize,
        rows: usize,
        pad_k: usize,
        w_src: &[u8],
        s_src: &[u8],
        gs: f32,
    ) -> Result<(), String> {
        let w_stride = pad_k / 2;
        let s_stride = pad_k.next_multiple_of(512) / 16;
        let wb = self.w.as_owned_mut()?;
        wb.as_mut_slice()[row_off * w_stride..(row_off + rows) * w_stride].copy_from_slice(w_src);
        let sb = self.s.as_owned_mut()?;
        sb.as_mut_slice()[row_off * s_stride..(row_off + rows) * s_stride].copy_from_slice(s_src);
        let fb = self.f.as_owned_mut()?;
        let fu = fb.as_u16_mut(fb.size / 2);
        fu[row_off..row_off + rows].fill(f32_to_bf16(gs));
        Ok(())
    }

    pub fn flush(&mut self) -> Result<(), String> {
        if let PhyBuf::Owned(b) = &mut self.w {
            b.flush()?;
        }
        if let PhyBuf::Owned(b) = &mut self.s {
            b.flush()?;
        }
        if let PhyBuf::Owned(b) = &mut self.f {
            b.flush()?;
        }
        Ok(())
    }
}

#[cfg(feature = "ax8860")]
pub(crate) struct DenseMlpWeights {
    pub gu: Nvfp4Proj,
    pub dn: Nvfp4Proj,
}

#[cfg(feature = "ax8860")]
pub(crate) struct MoeArena {
    pub gu_w: PhyBuf,
    pub gu_s: PhyBuf,
    pub dn_w: PhyBuf,
    pub dn_s: PhyBuf,
    pub s_gate: Vec<f32>,
    pub s_up: Vec<f32>,
    pub s_down: Vec<f32>,
}

#[cfg(feature = "ax8860")]
impl MoeArena {
    pub fn alloc_zero(ctx: &Context, n_slots: usize) -> Result<Self, String> {
        let mut gu_w = CmmBuf::alloc_cached(ctx, n_slots * EXPERT_GU_W_BYTES)?;
        let mut gu_s = CmmBuf::alloc_cached(ctx, n_slots * EXPERT_GU_S_BYTES)?;
        let mut dn_w = CmmBuf::alloc_cached(ctx, n_slots * EXPERT_DN_W_BYTES)?;
        let mut dn_s = CmmBuf::alloc_cached(ctx, n_slots * EXPERT_DN_S_BYTES)?;
        gu_w.as_mut_slice().fill(0);
        gu_s.as_mut_slice().fill(0);
        dn_w.as_mut_slice().fill(0);
        dn_s.as_mut_slice().fill(0);
        Ok(Self {
            gu_w: PhyBuf::Owned(gu_w),
            gu_s: PhyBuf::Owned(gu_s),
            dn_w: PhyBuf::Owned(dn_w),
            dn_s: PhyBuf::Owned(dn_s),
            s_gate: vec![0.0; n_slots],
            s_up: vec![0.0; n_slots],
            s_down: vec![0.0; n_slots],
        })
    }

    pub fn expert_phys(&self, slot: usize) -> [u64; 4] {
        let u = slot as u64;
        [
            self.gu_w.phy() + u * EXPERT_GU_W_BYTES as u64,
            self.gu_s.phy() + u * EXPERT_GU_S_BYTES as u64,
            self.dn_w.phy() + u * EXPERT_DN_W_BYTES as u64,
            self.dn_s.phy() + u * EXPERT_DN_S_BYTES as u64,
        ]
    }

    pub fn write_gate_or_up(
        &mut self,
        slot: usize,
        is_up: bool,
        w: &[u8],
        s: &[u8],
        gs: f32,
    ) -> Result<(), String> {
        let half_w = EXPERT_GU_W_BYTES / 2;
        let half_s = EXPERT_GU_S_BYTES / 2;
        let w_off = slot * EXPERT_GU_W_BYTES + usize::from(is_up) * half_w;
        let s_off = slot * EXPERT_GU_S_BYTES + usize::from(is_up) * half_s;
        self.gu_w.as_owned_mut()?.as_mut_slice()[w_off..w_off + half_w].copy_from_slice(w);
        self.gu_s.as_owned_mut()?.as_mut_slice()[s_off..s_off + half_s].copy_from_slice(s);
        if is_up {
            self.s_up[slot] = gs;
        } else {
            self.s_gate[slot] = gs;
        }
        Ok(())
    }

    pub fn write_down(&mut self, slot: usize, w: &[u8], s: &[u8], gs: f32) -> Result<(), String> {
        let w_off = slot * EXPERT_DN_W_BYTES;
        let s_off = slot * EXPERT_DN_S_BYTES;
        self.dn_w.as_owned_mut()?.as_mut_slice()[w_off..w_off + EXPERT_DN_W_BYTES]
            .copy_from_slice(w);
        self.dn_s.as_owned_mut()?.as_mut_slice()[s_off..s_off + EXPERT_DN_S_BYTES]
            .copy_from_slice(s);
        self.s_down[slot] = gs;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<(), String> {
        for b in [
            &mut self.gu_w,
            &mut self.gu_s,
            &mut self.dn_w,
            &mut self.dn_s,
        ] {
            if let PhyBuf::Owned(cmm) = b {
                cmm.flush()?;
            }
        }
        Ok(())
    }
}

#[cfg(feature = "ax8860")]
pub(crate) struct IndexerWeights {
    pub wq: Nvfp4Proj,
    pub wk: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub k_bias: Vec<f32>,
    pub weights_proj: Vec<f32>,
}

#[cfg(feature = "ax8860")]
pub(crate) enum FfnWeights {
    Dense(DenseMlpWeights),
    Moe {
        router_w: Vec<f32>,
        router_bias: Vec<f32>,
        arena: MoeArena,
    },
}

#[cfg(feature = "ax8860")]
pub(crate) struct LayerWeights {
    pub input_norm: Vec<f32>,
    pub q_a_kv_a: Nvfp4Proj,
    pub q_norm: Vec<f32>,
    pub q_b: Nvfp4Proj,
    pub kv_norm: Vec<f32>,
    pub kv_b_bf16: Vec<u16>,
    pub o_proj: Nvfp4Proj,
    pub indexer: Option<IndexerWeights>,
    pub post_attn_norm: Vec<f32>,
    pub ffn: FfnWeights,
}

#[cfg(feature = "ax8860")]
pub struct Glm53Weights {
    pub cfg: Glm53Config,
    pub(crate) layers: Vec<LayerWeights>,
    pub final_norm: Vec<f32>,
    pub(crate) lm_head: Vec<Nvfp4Proj>,
}

#[cfg(feature = "ax8860")]
impl Glm53Weights {
    /// Allocates empty zero-initialized owned CMM structures for streaming fill.
    pub fn alloc_owned(ctx: &Context, cfg: Glm53Config) -> Result<Self, String> {
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let indexer = if cfg.indexes(l) {
                Some(IndexerWeights {
                    wq: Nvfp4Proj::alloc_zero(ctx, GLM53_Q_TP4, GLM53_Q_LATENT)?,
                    wk: Vec::new(),
                    k_norm: Vec::new(),
                    k_bias: Vec::new(),
                    weights_proj: Vec::new(),
                })
            } else {
                None
            };
            let ffn = if l < cfg.dense_layers {
                FfnWeights::Dense(DenseMlpWeights {
                    gu: Nvfp4Proj::alloc_zero(ctx, 2 * GLM53_DENSE_INNER_PAD, GLM53_HIDDEN)?,
                    dn: Nvfp4Proj::alloc_zero(ctx, GLM53_HIDDEN, GLM53_DENSE_INNER_PAD)?,
                })
            } else {
                FfnWeights::Moe {
                    router_w: Vec::new(),
                    router_bias: Vec::new(),
                    arena: MoeArena::alloc_zero(ctx, GLM53_TOTAL_EXPERT_SLOTS)?,
                }
            };
            layers.push(LayerWeights {
                input_norm: Vec::new(),
                q_a_kv_a: Nvfp4Proj::alloc_zero(ctx, GLM53_Q_A_KV_A_PAD, GLM53_HIDDEN)?,
                q_norm: Vec::new(),
                q_b: Nvfp4Proj::alloc_zero(ctx, GLM53_Q_TP4, GLM53_Q_LATENT)?,
                kv_norm: Vec::new(),
                kv_b_bf16: Vec::new(),
                o_proj: Nvfp4Proj::alloc_zero(ctx, GLM53_HIDDEN, GLM53_O_TP4_IN)?,
                indexer,
                post_attn_norm: Vec::new(),
                ffn,
            });
        }
        let mut lm_head = Vec::with_capacity(GLM53_VOCAB_CHUNKS);
        for _ in 0..GLM53_VOCAB_CHUNKS {
            lm_head.push(Nvfp4Proj::alloc_zero(ctx, GLM53_VOCAB_CHUNK, GLM53_HIDDEN)?);
        }
        Ok(Self {
            cfg,
            layers,
            final_norm: Vec::new(),
            lm_head,
        })
    }

    /// Loads directly from a local safetensors directory, skipping `model.layers.78.*`.
    pub fn load_local(
        ctx: &Context,
        st: &StDir,
        cfg: Glm53Config,
        rank: usize,
        world: usize,
    ) -> Result<Self, String> {
        if world != 4 {
            return Err(format!("GLM-5.3 AX8860P requires world=4, got {world}"));
        }
        let mut out = Self::alloc_owned(ctx, cfg.clone())?;
        let head_r0 = rank * GLM53_LOCAL_HEADS;
        let q_r0 = head_r0 * (GLM53_NOPE + GLM53_ROPE);
        let kvb_r0 = head_r0 * (GLM53_NOPE + GLM53_V_HEAD_DIM);
        let kvb_r1 = kvb_r0 + GLM53_LOCAL_HEADS * (GLM53_NOPE + GLM53_V_HEAD_DIM);
        let o_c0 = rank * GLM53_O_TP4_IN;
        let d_r0 = rank * GLM53_DENSE_INNER_RAW;
        let e_r0 = rank * GLM53_MOE_INNER;

        let mut tmp_w = vec![0u8; GLM53_VOCAB_CHUNK * (GLM53_HIDDEN / 2)];
        let mut tmp_s = vec![0u8; GLM53_VOCAB_CHUNK * (GLM53_HIDDEN / 16)];

        for l in 0..cfg.n_layers {
            let p = format!("model.layers.{l}");
            let lw = &mut out.layers[l];
            lw.input_norm = st.read_f32(&format!("{p}.input_layernorm.weight"), 0, 0)?;
            lw.q_norm = st.read_f32(&format!("{p}.self_attn.q_a_layernorm.weight"), 0, 0)?;
            lw.kv_norm = st.read_f32(&format!("{p}.self_attn.kv_a_layernorm.weight"), 0, 0)?;
            lw.post_attn_norm =
                st.read_f32(&format!("{p}.post_attention_layernorm.weight"), 0, 0)?;
            lw.kv_b_bf16 =
                st.read_bf16(&format!("{p}.self_attn.kv_b_proj.weight"), kvb_r0, kvb_r1)?;

            load_slab_into(
                st,
                &format!("{p}.self_attn.q_a_proj"),
                0,
                GLM53_Q_LATENT,
                0,
                GLM53_HIDDEN,
                GLM53_Q_LATENT,
                GLM53_HIDDEN,
                &mut tmp_w,
                &mut tmp_s,
                |w, s, gs| {
                    lw.q_a_kv_a
                        .write_rows(0, GLM53_Q_LATENT, GLM53_HIDDEN, w, s, gs)
                },
            )?;
            load_slab_into(
                st,
                &format!("{p}.self_attn.kv_a_proj_with_mqa"),
                0,
                GLM53_KV_A_RAW,
                0,
                GLM53_HIDDEN,
                GLM53_KV_A_RAW,
                GLM53_HIDDEN,
                &mut tmp_w,
                &mut tmp_s,
                |w, s, gs| {
                    lw.q_a_kv_a
                        .write_rows(GLM53_Q_LATENT, GLM53_KV_A_RAW, GLM53_HIDDEN, w, s, gs)
                },
            )?;
            lw.q_a_kv_a.flush()?;

            load_slab_into(
                st,
                &format!("{p}.self_attn.q_b_proj"),
                q_r0,
                q_r0 + GLM53_Q_TP4,
                0,
                GLM53_Q_LATENT,
                GLM53_Q_TP4,
                GLM53_Q_LATENT,
                &mut tmp_w,
                &mut tmp_s,
                |w, s, gs| lw.q_b.write_rows(0, GLM53_Q_TP4, GLM53_Q_LATENT, w, s, gs),
            )?;
            lw.q_b.flush()?;

            load_slab_into(
                st,
                &format!("{p}.self_attn.o_proj"),
                0,
                GLM53_HIDDEN,
                o_c0,
                o_c0 + GLM53_O_TP4_IN,
                GLM53_HIDDEN,
                GLM53_O_TP4_IN,
                &mut tmp_w,
                &mut tmp_s,
                |w, s, gs| {
                    lw.o_proj
                        .write_rows(0, GLM53_HIDDEN, GLM53_O_TP4_IN, w, s, gs)
                },
            )?;
            lw.o_proj.flush()?;

            if let Some(ix) = lw.indexer.as_mut() {
                let ip = format!("{p}.self_attn.indexer");
                if st.has(&format!("{ip}.wk.weight")) {
                    load_slab_into(
                        st,
                        &format!("{ip}.wq_b"),
                        0,
                        GLM53_Q_TP4,
                        0,
                        GLM53_Q_LATENT,
                        GLM53_Q_TP4,
                        GLM53_Q_LATENT,
                        &mut tmp_w,
                        &mut tmp_s,
                        |w, s, gs| ix.wq.write_rows(0, GLM53_Q_TP4, GLM53_Q_LATENT, w, s, gs),
                    )?;
                    ix.wq.flush()?;
                    ix.wk = st.read_f32(&format!("{ip}.wk.weight"), 0, 0)?;
                    ix.k_norm = st.read_f32(&format!("{ip}.k_norm.weight"), 0, 0)?;
                    ix.k_bias = st.read_f32(&format!("{ip}.k_norm.bias"), 0, 0)?;
                    ix.weights_proj = st.read_f32(&format!("{ip}.weights_proj.weight"), 0, 0)?;
                } else {
                    lw.indexer = None;
                }
            }

            match &mut lw.ffn {
                FfnWeights::Dense(dm) => {
                    load_slab_into(
                        st,
                        &format!("{p}.mlp.gate_proj"),
                        d_r0,
                        d_r0 + GLM53_DENSE_INNER_RAW,
                        0,
                        GLM53_HIDDEN,
                        GLM53_DENSE_INNER_RAW,
                        GLM53_HIDDEN,
                        &mut tmp_w,
                        &mut tmp_s,
                        |w, s, gs| {
                            dm.gu
                                .write_rows(0, GLM53_DENSE_INNER_RAW, GLM53_HIDDEN, w, s, gs)
                        },
                    )?;
                    load_slab_into(
                        st,
                        &format!("{p}.mlp.up_proj"),
                        d_r0,
                        d_r0 + GLM53_DENSE_INNER_RAW,
                        0,
                        GLM53_HIDDEN,
                        GLM53_DENSE_INNER_RAW,
                        GLM53_HIDDEN,
                        &mut tmp_w,
                        &mut tmp_s,
                        |w, s, gs| {
                            dm.gu.write_rows(
                                GLM53_DENSE_INNER_PAD,
                                GLM53_DENSE_INNER_RAW,
                                GLM53_HIDDEN,
                                w,
                                s,
                                gs,
                            )
                        },
                    )?;
                    dm.gu.flush()?;
                    load_slab_into(
                        st,
                        &format!("{p}.mlp.down_proj"),
                        0,
                        GLM53_HIDDEN,
                        d_r0,
                        d_r0 + GLM53_DENSE_INNER_RAW,
                        GLM53_HIDDEN,
                        GLM53_DENSE_INNER_PAD,
                        &mut tmp_w,
                        &mut tmp_s,
                        |w, s, gs| {
                            dm.dn
                                .write_rows(0, GLM53_HIDDEN, GLM53_DENSE_INNER_PAD, w, s, gs)
                        },
                    )?;
                    dm.dn.flush()?;
                }
                FfnWeights::Moe {
                    router_w,
                    router_bias,
                    arena,
                } => {
                    *router_w = st.read_f32(&format!("{p}.mlp.gate.weight"), 0, 0)?;
                    *router_bias =
                        st.read_f32(&format!("{p}.mlp.gate.e_score_correction_bias"), 0, 0)?;
                    for e in 0..GLM53_EXPERTS {
                        let ep = format!("{p}.mlp.experts.{e}");
                        load_expert_into(st, &ep, e, e_r0, arena, &mut tmp_w, &mut tmp_s)?;
                    }
                    let sp = format!("{p}.mlp.shared_experts");
                    load_expert_into(
                        st,
                        &sp,
                        GLM53_SHARED_SLOT,
                        e_r0,
                        arena,
                        &mut tmp_w,
                        &mut tmp_s,
                    )?;
                    arena.flush()?;
                }
            }
            if rank == 0 && (l + 1).is_multiple_of(8) {
                eprintln!(
                    "[rank 0] GLM-5.3 local loaded layer {}/{}",
                    l + 1,
                    cfg.n_layers
                );
            }
        }

        out.final_norm = st.read_f32("model.norm.weight", 0, 0)?;
        let v_base = rank * GLM53_VOCAB_TP4_RAW;
        for ch in 0..GLM53_VOCAB_CHUNKS {
            let r0 = v_base + ch * GLM53_VOCAB_CHUNK;
            let r1 = (r0 + GLM53_VOCAB_CHUNK).min(v_base + GLM53_VOCAB_TP4_RAW);
            load_slab_into(
                st,
                "lm_head",
                r0,
                r1,
                0,
                GLM53_HIDDEN,
                GLM53_VOCAB_CHUNK,
                GLM53_HIDDEN,
                &mut tmp_w,
                &mut tmp_s,
                |w, s, gs| out.lm_head[ch].write_rows(0, GLM53_VOCAB_CHUNK, GLM53_HIDDEN, w, s, gs),
            )?;
            out.lm_head[ch].flush()?;
        }
        Ok(out)
    }

    /// Receives pushed TP=4 shards over a TCP stream from `ax8860_ms_stream_srv`.
    pub fn load_from_stream(
        ctx: &Context,
        rd: &mut impl Read,
        max_layers: Option<usize>,
    ) -> Result<Self, String> {
        let mut magic = [0u8; 4];
        rd.read_exact(&mut magic)
            .map_err(|e| format!("read stream magic: {e}"))?;
        if magic != STREAM_MAGIC {
            return Err(format!("bad stream magic {magic:?}"));
        }
        let op = read_u8(rd)?;
        if op != MSG_CONFIG {
            return Err(format!("expected MSG_CONFIG, got {op}"));
        }
        let cfg_bytes = read_bytes(rd)?;
        let cfg_str = String::from_utf8(cfg_bytes).map_err(|e| e.to_string())?;
        let mut cfg = Glm53Config::from_json(&cfg_str)?;
        if let Some(lim) = max_layers {
            cfg.n_layers = cfg.n_layers.min(lim);
        }
        let mut out = Self::alloc_owned(ctx, cfg)?;
        loop {
            match read_u8(rd)? {
                MSG_NVFP4_SLAB => {
                    let kind = SlabKind::from_u8(read_u8(rd)?)?;
                    let layer = read_u16(rd)? as usize;
                    let sub_idx = read_u16(rd)? as usize;
                    let gs = read_f32(rd)?;
                    let w = read_bytes(rd)?;
                    let s = read_bytes(rd)?;
                    out.apply_nvfp4_slab(kind, layer, sub_idx, gs, &w, &s)?;
                }
                MSG_CPU_F32 => {
                    let kind = CpuTensorKind::from_u8(read_u8(rd)?)?;
                    let layer = read_u16(rd)? as usize;
                    let raw = read_bytes(rd)?;
                    out.apply_cpu_f32(kind, layer, &raw)?;
                }
                MSG_CPU_BF16 => {
                    let kind = CpuTensorKind::from_u8(read_u8(rd)?)?;
                    let layer = read_u16(rd)? as usize;
                    let raw = read_bytes(rd)?;
                    out.apply_cpu_bf16(kind, layer, &raw)?;
                }
                MSG_WEIGHTS_DONE => break,
                other => return Err(format!("unexpected stream opcode {other}")),
            }
        }
        out.flush_all()?;
        Ok(out)
    }

    /// Receives host-HDMA CMM physical address manifest + CPU tensors.
    pub fn load_from_usrwork(
        ch: &DeviceWorkerChannel,
        max_layers: Option<usize>,
    ) -> Result<Self, String> {
        let msg_cfg = ch.recv_framed()?;
        let mut cur = Cursor::new(&msg_cfg[..]);
        if read_u8(&mut cur)? != MSG_CONFIG {
            return Err("usrwork: expected MSG_CONFIG".into());
        }
        let cfg_str = String::from_utf8(read_bytes(&mut cur)?).map_err(|e| e.to_string())?;
        let mut cfg = Glm53Config::from_json(&cfg_str)?;
        if let Some(lim) = max_layers {
            cfg.n_layers = cfg.n_layers.min(lim);
        }

        let msg_phy = ch.recv_framed()?;
        let mut cur = Cursor::new(&msg_phy[..]);
        if read_u8(&mut cur)? != MSG_PHY_MANIFEST {
            return Err("usrwork: expected MSG_PHY_MANIFEST".into());
        }
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let q_a_kv_a = Nvfp4Proj::from_external(decode_phy_proj(&mut cur)?);
            let q_b = Nvfp4Proj::from_external(decode_phy_proj(&mut cur)?);
            let o_proj = Nvfp4Proj::from_external(decode_phy_proj(&mut cur)?);
            let has_idx = read_u8(&mut cur)? != 0;
            let indexer = if has_idx {
                Some(IndexerWeights {
                    wq: Nvfp4Proj::from_external(decode_phy_proj(&mut cur)?),
                    wk: Vec::new(),
                    k_norm: Vec::new(),
                    k_bias: Vec::new(),
                    weights_proj: Vec::new(),
                })
            } else {
                None
            };
            let ffn = if l < cfg.dense_layers {
                let gu = Nvfp4Proj::from_external(decode_phy_proj(&mut cur)?);
                let dn = Nvfp4Proj::from_external(decode_phy_proj(&mut cur)?);
                FfnWeights::Dense(DenseMlpWeights { gu, dn })
            } else {
                let phy_gu_w = read_u64(&mut cur)?;
                let phy_gu_s = read_u64(&mut cur)?;
                let phy_dn_w = read_u64(&mut cur)?;
                let phy_dn_s = read_u64(&mut cur)?;
                let mut s_gate = vec![0.0f32; GLM53_TOTAL_EXPERT_SLOTS];
                let mut s_up = vec![0.0f32; GLM53_TOTAL_EXPERT_SLOTS];
                let mut s_down = vec![0.0f32; GLM53_TOTAL_EXPERT_SLOTS];
                for v in &mut s_gate {
                    *v = read_f32(&mut cur)?;
                }
                for v in &mut s_up {
                    *v = read_f32(&mut cur)?;
                }
                for v in &mut s_down {
                    *v = read_f32(&mut cur)?;
                }
                FfnWeights::Moe {
                    router_w: Vec::new(),
                    router_bias: Vec::new(),
                    arena: MoeArena {
                        gu_w: PhyBuf::External { phy: phy_gu_w },
                        gu_s: PhyBuf::External { phy: phy_gu_s },
                        dn_w: PhyBuf::External { phy: phy_dn_w },
                        dn_s: PhyBuf::External { phy: phy_dn_s },
                        s_gate,
                        s_up,
                        s_down,
                    },
                }
            };
            layers.push(LayerWeights {
                input_norm: Vec::new(),
                q_a_kv_a,
                q_norm: Vec::new(),
                q_b,
                kv_norm: Vec::new(),
                kv_b_bf16: Vec::new(),
                o_proj,
                indexer,
                post_attn_norm: Vec::new(),
                ffn,
            });
        }
        let mut lm_head = Vec::with_capacity(GLM53_VOCAB_CHUNKS);
        for _ in 0..GLM53_VOCAB_CHUNKS {
            lm_head.push(Nvfp4Proj::from_external(decode_phy_proj(&mut cur)?));
        }

        let mut out = Self {
            cfg,
            layers,
            final_norm: Vec::new(),
            lm_head,
        };
        loop {
            let msg_cpu = ch.recv_framed()?;
            let mut cur = Cursor::new(&msg_cpu[..]);
            match read_u8(&mut cur)? {
                MSG_CPU_F32 => {
                    let kind = CpuTensorKind::from_u8(read_u8(&mut cur)?)?;
                    let layer = read_u16(&mut cur)? as usize;
                    let raw = read_bytes(&mut cur)?;
                    out.apply_cpu_f32(kind, layer, &raw)?;
                }
                MSG_CPU_BF16 => {
                    let kind = CpuTensorKind::from_u8(read_u8(&mut cur)?)?;
                    let layer = read_u16(&mut cur)? as usize;
                    let raw = read_bytes(&mut cur)?;
                    out.apply_cpu_bf16(kind, layer, &raw)?;
                }
                MSG_WEIGHTS_DONE => break,
                other => return Err(format!("usrwork: unexpected weight opcode {other}")),
            }
        }
        Ok(out)
    }

    fn apply_nvfp4_slab(
        &mut self,
        kind: SlabKind,
        layer: usize,
        sub_idx: usize,
        gs: f32,
        w: &[u8],
        s: &[u8],
    ) -> Result<(), String> {
        if kind == SlabKind::LmHeadChunk {
            return self.lm_head[sub_idx].write_rows(0, GLM53_VOCAB_CHUNK, GLM53_HIDDEN, w, s, gs);
        }
        if layer >= self.layers.len() {
            return Ok(());
        }
        let lw = &mut self.layers[layer];
        match kind {
            SlabKind::Qa => lw
                .q_a_kv_a
                .write_rows(0, GLM53_Q_LATENT, GLM53_HIDDEN, w, s, gs),
            SlabKind::Kva => {
                lw.q_a_kv_a
                    .write_rows(GLM53_Q_LATENT, GLM53_KV_A_RAW, GLM53_HIDDEN, w, s, gs)
            }
            SlabKind::Qb => lw.q_b.write_rows(0, GLM53_Q_TP4, GLM53_Q_LATENT, w, s, gs),
            SlabKind::OProj => lw
                .o_proj
                .write_rows(0, GLM53_HIDDEN, GLM53_O_TP4_IN, w, s, gs),
            SlabKind::IdxWq => {
                if let Some(ix) = lw.indexer.as_mut() {
                    ix.wq.write_rows(0, GLM53_Q_TP4, GLM53_Q_LATENT, w, s, gs)?;
                }
                Ok(())
            }
            SlabKind::DenseGate => {
                let FfnWeights::Dense(dm) = &mut lw.ffn else {
                    return Err(format!("L{layer}: DenseGate on MoE layer"));
                };
                dm.gu
                    .write_rows(0, GLM53_DENSE_INNER_RAW, GLM53_HIDDEN, w, s, gs)
            }
            SlabKind::DenseUp => {
                let FfnWeights::Dense(dm) = &mut lw.ffn else {
                    return Err(format!("L{layer}: DenseUp on MoE layer"));
                };
                dm.gu.write_rows(
                    GLM53_DENSE_INNER_PAD,
                    GLM53_DENSE_INNER_RAW,
                    GLM53_HIDDEN,
                    w,
                    s,
                    gs,
                )
            }
            SlabKind::DenseDown => {
                let FfnWeights::Dense(dm) = &mut lw.ffn else {
                    return Err(format!("L{layer}: DenseDown on MoE layer"));
                };
                dm.dn
                    .write_rows(0, GLM53_HIDDEN, GLM53_DENSE_INNER_PAD, w, s, gs)
            }
            SlabKind::ExpertGate | SlabKind::ExpertUp => {
                let FfnWeights::Moe { arena, .. } = &mut lw.ffn else {
                    return Err(format!("L{layer}: ExpertGate/Up on Dense layer"));
                };
                arena.write_gate_or_up(sub_idx, kind == SlabKind::ExpertUp, w, s, gs)
            }
            SlabKind::ExpertDown => {
                let FfnWeights::Moe { arena, .. } = &mut lw.ffn else {
                    return Err(format!("L{layer}: ExpertDown on Dense layer"));
                };
                arena.write_down(sub_idx, w, s, gs)
            }
            SlabKind::LmHeadChunk => unreachable!(),
        }
    }

    fn apply_cpu_f32(
        &mut self,
        kind: CpuTensorKind,
        layer: usize,
        raw: &[u8],
    ) -> Result<(), String> {
        let mut vals = vec![0.0f32; raw.len() / 4];
        for (i, slot) in vals.iter_mut().enumerate() {
            *slot = f32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap());
        }
        if kind == CpuTensorKind::FinalNorm {
            self.final_norm = vals;
            return Ok(());
        }
        if layer >= self.layers.len() {
            return Ok(());
        }
        let lw = &mut self.layers[layer];
        match kind {
            CpuTensorKind::InputNorm => lw.input_norm = vals,
            CpuTensorKind::QNorm => lw.q_norm = vals,
            CpuTensorKind::KvNorm => lw.kv_norm = vals,
            CpuTensorKind::PostAttnNorm => lw.post_attn_norm = vals,
            CpuTensorKind::IdxWk => {
                if let Some(ix) = lw.indexer.as_mut() {
                    ix.wk = vals;
                }
            }
            CpuTensorKind::IdxKNorm => {
                if let Some(ix) = lw.indexer.as_mut() {
                    ix.k_norm = vals;
                }
            }
            CpuTensorKind::IdxKBias => {
                if let Some(ix) = lw.indexer.as_mut() {
                    ix.k_bias = vals;
                }
            }
            CpuTensorKind::IdxWeights => {
                if let Some(ix) = lw.indexer.as_mut() {
                    ix.weights_proj = vals;
                }
            }
            CpuTensorKind::RouterW => {
                if let FfnWeights::Moe { router_w, .. } = &mut lw.ffn {
                    *router_w = vals;
                }
            }
            CpuTensorKind::RouterBias => {
                if let FfnWeights::Moe { router_bias, .. } = &mut lw.ffn {
                    *router_bias = vals;
                }
            }
            CpuTensorKind::KvB | CpuTensorKind::FinalNorm => {}
        }
        Ok(())
    }

    fn apply_cpu_bf16(
        &mut self,
        kind: CpuTensorKind,
        layer: usize,
        raw: &[u8],
    ) -> Result<(), String> {
        if layer >= self.layers.len() {
            return Ok(());
        }
        if kind == CpuTensorKind::KvB {
            let mut vals = vec![0u16; raw.len() / 2];
            for (i, slot) in vals.iter_mut().enumerate() {
                *slot = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
            }
            self.layers[layer].kv_b_bf16 = vals;
        }
        Ok(())
    }

    fn flush_all(&mut self) -> Result<(), String> {
        for lw in &mut self.layers {
            lw.q_a_kv_a.flush()?;
            lw.q_b.flush()?;
            lw.o_proj.flush()?;
            if let Some(ix) = lw.indexer.as_mut() {
                ix.wq.flush()?;
            }
            match &mut lw.ffn {
                FfnWeights::Dense(dm) => {
                    dm.gu.flush()?;
                    dm.dn.flush()?;
                }
                FfnWeights::Moe { arena, .. } => arena.flush()?,
            }
        }
        for ch in &mut self.lm_head {
            ch.flush()?;
        }
        Ok(())
    }
}

#[cfg(feature = "ax8860")]
#[allow(clippy::too_many_arguments)]
fn load_slab_into(
    st: &StDir,
    stem: &str,
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
    pad_rows: usize,
    pad_k: usize,
    tmp_w: &mut [u8],
    tmp_s: &mut [u8],
    mut commit: impl FnMut(&[u8], &[u8], f32) -> Result<(), String>,
) -> Result<(), String> {
    let w_len = pad_rows * (pad_k / 2);
    let s_len = pad_rows * (pad_k.next_multiple_of(512) / 16);
    let gs = st.load_nvfp4(
        stem,
        r0,
        r1,
        c0,
        c1,
        pad_rows,
        pad_k,
        &mut tmp_w[..w_len],
        &mut tmp_s[..s_len],
    )?;
    commit(&tmp_w[..w_len], &tmp_s[..s_len], gs)
}

#[cfg(feature = "ax8860")]
fn load_expert_into(
    st: &StDir,
    prefix: &str,
    slot: usize,
    e_r0: usize,
    arena: &mut MoeArena,
    tmp_w: &mut [u8],
    tmp_s: &mut [u8],
) -> Result<(), String> {
    let half_w = EXPERT_GU_W_BYTES / 2;
    let half_s = EXPERT_GU_S_BYTES / 2;
    let gs_g = st.load_nvfp4(
        &format!("{prefix}.gate_proj"),
        e_r0,
        e_r0 + GLM53_MOE_INNER,
        0,
        GLM53_HIDDEN,
        GLM53_MOE_INNER,
        GLM53_HIDDEN,
        &mut tmp_w[..half_w],
        &mut tmp_s[..half_s],
    )?;
    arena.write_gate_or_up(slot, false, &tmp_w[..half_w], &tmp_s[..half_s], gs_g)?;

    let gs_u = st.load_nvfp4(
        &format!("{prefix}.up_proj"),
        e_r0,
        e_r0 + GLM53_MOE_INNER,
        0,
        GLM53_HIDDEN,
        GLM53_MOE_INNER,
        GLM53_HIDDEN,
        &mut tmp_w[..half_w],
        &mut tmp_s[..half_s],
    )?;
    arena.write_gate_or_up(slot, true, &tmp_w[..half_w], &tmp_s[..half_s], gs_u)?;

    let gs_d = st.load_nvfp4(
        &format!("{prefix}.down_proj"),
        0,
        GLM53_HIDDEN,
        e_r0,
        e_r0 + GLM53_MOE_INNER,
        GLM53_HIDDEN,
        GLM53_MOE_INNER,
        &mut tmp_w[..EXPERT_DN_W_BYTES],
        &mut tmp_s[..EXPERT_DN_S_BYTES],
    )?;
    arena.write_down(
        slot,
        &tmp_w[..EXPERT_DN_W_BYTES],
        &tmp_s[..EXPERT_DN_S_BYTES],
        gs_d,
    )
}
