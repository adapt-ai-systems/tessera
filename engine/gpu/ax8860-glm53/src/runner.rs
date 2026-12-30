//! 4-chip TP=4 AX8860P GLM-5.3 NVFP4 step runner.

#[cfg(feature = "ax8860")]
use super::doorbell::{
    C2cExchangeFn, GLM53_B1_BATCH, GLM53_B1_BLOCKS, GLM53_B1_GROUPS, GLM53_B1_SLOTS, GLM53_HIDDEN,
    GLM53_LOCAL_HEADS, GLM53_O_TP4_IN, GLM53_Q_A_KV_A_PAD, GLM53_Q_LATENT, GLM53_Q_TP4,
    GLM53_VOCAB_CHUNK, GLM53_VOCAB_CHUNKS, GLM53_VOCAB_TP4_RAW, Glm53Doorbell, ResidentC2cSetup,
};
#[cfg(feature = "ax8860")]
use super::ops::{
    Glm53Rope, apply_rope_interleaved, indexer_step, mla_absorbed_decode, rms_norm_f32,
    route_glm53_par,
};
#[cfg(feature = "ax8860")]
use super::protocol::{MSG_EMBED_REQ, MSG_EMBED_RESP, read_bytes, read_u8, write_u8, write_u32};
#[cfg(feature = "ax8860")]
use super::weights::{FfnWeights, GLM53_SHARED_SLOT, Glm53Config, Glm53KvCaches, Glm53Weights};
#[cfg(feature = "ax8860")]
use crate::comm::AllReduceBf16;
#[cfg(feature = "ax8860")]
use crate::st::StDir;
#[cfg(feature = "ax8860")]
use std::io::Write;
#[cfg(feature = "ax8860")]
use std::net::TcpStream;
#[cfg(feature = "ax8860")]
use std::path::PathBuf;
#[cfg(feature = "ax8860")]
use tessera_ax8860::gpukit::Context;
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::doorbell::{CmmBuf, encode_addr, select_slots, write_table};
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::gguf::{bf16_to_f32, f32_to_bf16};
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::math::{argmax_bf16, axpy_bf16, bf16_to_f32_slice, f32_to_bf16_slice};
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::pool::ThreadPool;

/// Host-side embedding lookup source (`0 bytes` in CMM!).
#[cfg(feature = "ax8860")]
pub enum EmbedProvider {
    /// Lazy single-row `pread` from local safetensors dir.
    Local(StDir),
    /// Remote lookup over TCP from `ax8860_ms_stream_srv`.
    Tcp(TcpStream),
    /// Caller supplies the embedding row directly per step (used.
    CallerProvided,
}

#[cfg(feature = "ax8860")]
impl EmbedProvider {
    pub fn lookup(&mut self, token_id: u32, hidden: usize) -> Result<Vec<u16>, String> {
        match self {
            Self::Local(st) => {
                let r = token_id as usize;
                st.read_bf16("model.embed_tokens.weight", r, r + 1)
            }
            Self::Tcp(stream) => {
                write_u8(stream, MSG_EMBED_REQ)?;
                write_u32(stream, token_id)?;
                stream.flush().map_err(|e| e.to_string())?;
                let op = read_u8(stream)?;
                if op != MSG_EMBED_RESP {
                    return Err(format!("expected MSG_EMBED_RESP, got {op}"));
                }
                let raw = read_bytes(stream)?;
                if raw.len() != hidden * 2 {
                    return Err(format!("embed len {} != {}", raw.len(), hidden * 2));
                }
                let mut out = vec![0u16; hidden];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
                }
                Ok(out)
            }
            Self::CallerProvided => {
                Err("EmbedProvider::CallerProvided requires step_embed()".into())
            }
        }
    }
}

/// 4-chip TP=4 AX8860P GLM-5.3 NVFP4 runner.
#[cfg(feature = "ax8860")]
fn exec_proj(
    db: &mut Glm53Doorbell,
    buf_tbl: &mut CmmBuf,
    in_phy: u64,
    p: &super::weights::Nvfp4Proj,
    out_phy: u64,
    cmd: &tessera_ax8860::qwen4::doorbell::CmdLayout,
    chain_ar: bool,
) -> Result<bool, String> {
    write_table(buf_tbl, &[in_phy, p.w.phy(), p.s.phy(), p.f.phy(), out_phy])?;
    db.exec_cmd(cmd, buf_tbl.phy, &[], chain_ar)
}

#[cfg(feature = "ax8860")]
pub struct Glm53Runner<C: AllReduceBf16> {
    pub cfg: Glm53Config,
    rank: usize,
    comm: C,
    embed: EmbedProvider,
    weights: Glm53Weights,
    db: Glm53Doorbell,
    pool: ThreadPool,
    rope: Glm53Rope,
    caches: Glm53KvCaches,
    buf_hid: CmmBuf,
    buf_qakva: CmmBuf,
    buf_qlat: CmmBuf,
    buf_q: CmmBuf,
    buf_o_in: CmmBuf,
    buf_out_hid: CmmBuf,
    buf_parts: CmmBuf,
    buf_logits: CmmBuf,
    buf_tbl: CmmBuf,
}

#[cfg(feature = "ax8860")]
impl<C: AllReduceBf16> Glm53Runner<C> {
    pub fn new(
        ctx: &Context,
        weights: Glm53Weights,
        embed: EmbedProvider,
        comm: C,
        cache_dir: Option<PathBuf>,
        max_seq: usize,
        threads: usize,
    ) -> Result<Self, String> {
        Self::new_with_c2c(ctx, weights, embed, comm, cache_dir, max_seq, threads, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_c2c<'a>(
        ctx: &Context,
        weights: Glm53Weights,
        embed: EmbedProvider,
        comm: C,
        cache_dir: Option<PathBuf>,
        max_seq: usize,
        threads: usize,
        c2c_exchange: Option<C2cExchangeFn<'a>>,
    ) -> Result<Self, String> {
        let rank = comm.rank();
        let world = comm.world_size();
        if world != 4 {
            return Err(format!(
                "GLM-5.3 AX8860P requires world_size=4, got {world}"
            ));
        }
        let cfg = weights.cfg.clone();
        let buf_out_hid = CmmBuf::alloc_cached(ctx, GLM53_HIDDEN * 2)?;
        let c2c_setup = c2c_exchange.map(|exchange| ResidentC2cSetup {
            rank: rank as u8,
            buf_out_hid_phy: buf_out_hid.phy,
            buf_out_hid_bytes: GLM53_HIDDEN * 2,
            exchange,
        });
        let db = Glm53Doorbell::start_with_c2c(ctx, cache_dir, c2c_setup)?;
        let pool = ThreadPool::new(threads);
        let rope = Glm53Rope::build(cfg.rope, max_seq, cfg.rope_theta);
        let caches = Glm53KvCaches::new(&cfg, max_seq);

        let buf_hid = CmmBuf::alloc_cached(ctx, GLM53_HIDDEN * 2)?;
        let buf_qakva = CmmBuf::alloc_cached(ctx, GLM53_Q_A_KV_A_PAD * 2)?;
        let buf_qlat = CmmBuf::alloc_cached(ctx, GLM53_Q_LATENT * 2)?;
        let buf_q = CmmBuf::alloc_cached(ctx, GLM53_Q_TP4 * 2)?;
        let buf_o_in = CmmBuf::alloc_cached(ctx, GLM53_O_TP4_IN * 2)?;
        let buf_parts = CmmBuf::alloc_cached(ctx, 4 * GLM53_HIDDEN * 4)?;
        let buf_logits = CmmBuf::alloc_cached(ctx, GLM53_VOCAB_CHUNK * 2)?;
        let buf_tbl = CmmBuf::alloc_uncached(ctx, 16 * 8)?;

        Ok(Self {
            cfg,
            rank,
            comm,
            embed,
            weights,
            db,
            pool,
            rope,
            caches,
            buf_hid,
            buf_qakva,
            buf_qlat,
            buf_q,
            buf_o_in,
            buf_out_hid,
            buf_parts,
            buf_logits,
            buf_tbl,
        })
    }

    pub fn reset(&mut self) {
        self.caches.reset();
    }

    /// Runs one token decode step using `EmbedProvider` for `embed_tokens`.
    pub fn step_token(&mut self, token_id: u32, pos: usize) -> Result<u32, String> {
        let emb = self.embed.lookup(token_id, self.cfg.hidden_size)?;
        self.step_embed(&emb, pos)
    }

    /// Runs one 78-layer TP=4 decode step given the host-looked-up `embed_bf16[6144]`.
    pub fn step_embed(&mut self, embed_bf16: &[u16], pos: usize) -> Result<u32, String> {
        let dim = self.cfg.hidden_size;
        let eps = self.cfg.eps;
        let qlat = self.cfg.q_latent;
        let kvlat = self.cfg.kv_latent;
        let rope_d = self.cfg.rope;
        let kv_stride = kvlat + rope_d;
        let attn_scale = 1.0 / ((self.cfg.nope + rope_d) as f32).sqrt();
        let (cos, sin) = self.rope.slice(pos);

        let mut x = vec![0.0f32; dim];
        bf16_to_f32_slice(&embed_bf16[..dim], &mut x);
        let mut h_norm = vec![0.0f32; dim];
        let mut qa_f = vec![0.0f32; qlat];
        let mut qr_f = vec![0.0f32; qlat];
        let mut kv_f = vec![0.0f32; kvlat];
        let mut kv_n = vec![0.0f32; kvlat];
        let mut kr_f = vec![0.0f32; rope_d];
        let mut ar_buf = vec![0u16; dim];

        self.caches.last_picked = None;

        for l in 0..self.cfg.n_layers {
            // 1. Attention RMSNorm + fused q_a / kv_a_with_mqa projection.
            rms_norm_f32(&x, &self.weights.layers[l].input_norm, eps, &mut h_norm);
            f32_to_bf16_slice(&h_norm, self.buf_hid.as_u16_mut(dim));
            self.buf_hid.flush()?;
            {
                let cmd = self.db.cmds.q_a_kv_a.clone();
                exec_proj(
                    &mut self.db,
                    &mut self.buf_tbl,
                    self.buf_hid.phy,
                    &self.weights.layers[l].q_a_kv_a,
                    self.buf_qakva.phy,
                    &cmd,
                    false,
                )?;
            }
            self.buf_qakva.invalidate()?;
            {
                let raw = self.buf_qakva.as_u16_mut(GLM53_Q_A_KV_A_PAD);
                bf16_to_f32_slice(&raw[..qlat], &mut qa_f);
                bf16_to_f32_slice(&raw[qlat..qlat + kvlat], &mut kv_f);
                bf16_to_f32_slice(&raw[qlat + kvlat..qlat + kvlat + rope_d], &mut kr_f);
            }

            // 2. Q/KV latent RMSNorms + interleaved RoPE on shared.
            rms_norm_f32(&qa_f, &self.weights.layers[l].q_norm, eps, &mut qr_f);
            rms_norm_f32(&kv_f, &self.weights.layers[l].kv_norm, eps, &mut kv_n);
            apply_rope_interleaved(&mut kr_f, cos, sin);
            {
                let dst = &mut self.caches.kv[l][pos * kv_stride..(pos + 1) * kv_stride];
                f32_to_bf16_slice(&kv_n, &mut dst[..kvlat]);
                f32_to_bf16_slice(&kr_f, &mut dst[kvlat..kv_stride]);
            }
            f32_to_bf16_slice(&qr_f, self.buf_qlat.as_u16_mut(qlat));
            self.buf_qlat.flush()?;

            // 3. Optional sparse indexer (reused across non-indexing layers).
            if self.weights.layers[l]
                .indexer
                .as_ref()
                .is_some_and(|ix| !ix.wk.is_empty())
            {
                let need_q_idx = pos + 1 > self.cfg.index_topk;
                if need_q_idx {
                    let cmd = self.db.cmds.q_b_tp4.clone();
                    let ix = self.weights.layers[l].indexer.as_ref().unwrap();
                    exec_proj(
                        &mut self.db,
                        &mut self.buf_tbl,
                        self.buf_qlat.phy,
                        &ix.wq,
                        self.buf_q.phy,
                        &cmd,
                        false,
                    )?;
                    self.buf_q.invalidate()?;
                }
                let q_idx_bf16: &[u16] = if need_q_idx {
                    self.buf_q.as_u16_mut(GLM53_Q_TP4)
                } else {
                    &[]
                };
                let ix = self.weights.layers[l].indexer.as_ref().unwrap();
                self.caches.last_picked = indexer_step(
                    &self.pool,
                    &h_norm,
                    q_idx_bf16,
                    &ix.wk,
                    &ix.k_norm,
                    &ix.k_bias,
                    &ix.weights_proj,
                    &mut self.caches.idx_k[l],
                    pos,
                    self.cfg.index_n_heads,
                    self.cfg.index_head_dim,
                    self.cfg.index_topk,
                    eps,
                    cos,
                    sin,
                    self.cfg.indexer_rope_interleave,
                );
            }

            // 4. Q_b TP=4 projection on NPU (16 local heads.
            {
                let cmd = self.db.cmds.q_b_tp4.clone();
                exec_proj(
                    &mut self.db,
                    &mut self.buf_tbl,
                    self.buf_qlat.phy,
                    &self.weights.layers[l].q_b,
                    self.buf_q.phy,
                    &cmd,
                    false,
                )?;
            }
            self.buf_q.invalidate()?;

            // 5. Absorbed MLA decode on 16 local heads (CPU ThreadPool).
            {
                let q_bf16 = self.buf_q.as_u16_mut(GLM53_Q_TP4);
                let o_in = self.buf_o_in.as_u16_mut(GLM53_O_TP4_IN);
                mla_absorbed_decode(
                    &self.pool,
                    q_bf16,
                    cos,
                    sin,
                    &self.caches.kv[l],
                    pos + 1,
                    self.caches.last_picked.as_deref(),
                    &self.weights.layers[l].kv_b_bf16,
                    GLM53_LOCAL_HEADS,
                    self.cfg.nope,
                    rope_d,
                    kvlat,
                    self.cfg.v_head_dim,
                    attn_scale,
                    o_in,
                );
            }
            self.buf_o_in.flush()?;

            // 6. O_proj TP=4 on NPU + 12 KB BF16.
            {
                let cmd = self.db.cmds.o_proj_tp4.clone();
                let reduced = exec_proj(
                    &mut self.db,
                    &mut self.buf_tbl,
                    self.buf_o_in.phy,
                    &self.weights.layers[l].o_proj,
                    self.buf_out_hid.phy,
                    &cmd,
                    true,
                )?;
                self.buf_out_hid.invalidate()?;
                if reduced {
                    axpy_bf16(&mut x, self.buf_out_hid.as_u16_mut(dim), 1.0);
                } else {
                    ar_buf.copy_from_slice(self.buf_out_hid.as_u16_mut(dim));
                    self.comm.all_reduce_bf16(&mut ar_buf)?;
                    axpy_bf16(&mut x, &ar_buf, 1.0);
                }
            }

            // 7. Post-attention RMSNorm + Dense MLP (L0..2) or MoE+Shared (L3..77).
            rms_norm_f32(&x, &self.weights.layers[l].post_attn_norm, eps, &mut h_norm);
            f32_to_bf16_slice(&h_norm, self.buf_hid.as_u16_mut(dim));
            self.buf_hid.flush()?;

            let ffn_reduced = match &self.weights.layers[l].ffn {
                FfnWeights::Dense(dm) => {
                    write_table(
                        &mut self.buf_tbl,
                        &[
                            self.buf_hid.phy,
                            dm.gu.w.phy(),
                            dm.gu.s.phy(),
                            dm.gu.f.phy(),
                            dm.dn.w.phy(),
                            dm.dn.s.phy(),
                            dm.dn.f.phy(),
                            self.buf_out_hid.phy,
                            self.buf_parts.phy,
                        ],
                    )?;
                    let cmd = self.db.cmds.dense_mlp_tp4.clone();
                    self.db.exec_cmd(&cmd, self.buf_tbl.phy, &[], true)?
                }
                FfnWeights::Moe {
                    router_w,
                    router_bias,
                    arena,
                } => {
                    let (ids, wts) = route_glm53_par(
                        &self.pool,
                        &h_norm,
                        router_w,
                        router_bias,
                        self.cfg.n_routed_experts,
                        self.cfg.top_k,
                        self.cfg.route_scale,
                    );
                    let n_active = ids.len() + usize::from(self.cfg.n_shared_experts > 0);
                    let (mask, slots, ns) = select_slots(n_active, GLM53_B1_BLOCKS);
                    debug_assert_eq!(ns, n_active);
                    let sc_phy = self.db.moe_scales_b1.phy;
                    let sc_u16 = self
                        .db
                        .moe_scales_b1
                        .as_u16_mut(GLM53_B1_SLOTS * (1 + GLM53_B1_BATCH) * 16);
                    sc_u16.fill(0);
                    let tbl_words = unsafe {
                        std::slice::from_raw_parts_mut(
                            self.db.moe_table_b1.vir as *mut i32,
                            (4 + 4 * GLM53_B1_SLOTS) * 2,
                        )
                    };
                    tbl_words.fill(0);
                    let mut put = |idx: usize, phy: u64| {
                        let [lo, hi] = encode_addr(phy);
                        tbl_words[2 * idx] = lo;
                        tbl_words[2 * idx + 1] = hi;
                    };
                    put(0, self.buf_hid.phy);
                    put(1, sc_phy);
                    for i in 0..n_active {
                        let sl = slots[i];
                        let (eid, rw) = if i < ids.len() {
                            (ids[i], wts[i])
                        } else {
                            (GLM53_SHARED_SLOT, 1.0f32)
                        };
                        let [gu_w, gu_s, dn_w, dn_s] = arena.expert_phys(eid);
                        let sg = arena.s_gate[eid];
                        let su = arena.s_up[eid];
                        let sd = arena.s_down[eid];
                        let sb = sl * (1 + GLM53_B1_BATCH) * 16;
                        let sg_bf16 = f32_to_bf16(sg);
                        let sg_eff = bf16_to_f32(sg_bf16);
                        if sg_eff != 0.0 {
                            let fac_bf16 = f32_to_bf16(rw * sd * (su / sg_eff));
                            sc_u16[sb..sb + 16].fill(sg_bf16);
                            sc_u16[sb + 16..sb + 32].fill(fac_bf16);
                        }
                        put(2 + 4 * sl, gu_w);
                        put(2 + 4 * sl + 1, gu_s);
                        put(2 + 4 * sl + 2, dn_w);
                        put(2 + 4 * sl + 3, dn_s);
                    }
                    put(2 + 4 * GLM53_B1_SLOTS, self.buf_out_hid.phy);
                    put(3 + 4 * GLM53_B1_SLOTS, self.buf_parts.phy);

                    let fw = self
                        .db
                        .cmds
                        .moe_experts_tp4
                        .flag_word
                        .ok_or("missing moe_experts_tp4 flag word")?;
                    let mut fl = Vec::new();
                    for g in 0..GLM53_B1_GROUPS {
                        if (mask >> g) & 1 != 0 {
                            fl.push((fw + g, 1));
                        }
                    }
                    let cmd = self.db.cmds.moe_experts_tp4.clone();
                    self.db
                        .exec_cmd(&cmd, self.db.moe_table_b1.phy, &fl, true)?
                }
            };
            self.buf_out_hid.invalidate()?;
            if ffn_reduced {
                axpy_bf16(&mut x, self.buf_out_hid.as_u16_mut(dim), 1.0);
            } else {
                ar_buf.copy_from_slice(self.buf_out_hid.as_u16_mut(dim));
                self.comm.all_reduce_bf16(&mut ar_buf)?;
                axpy_bf16(&mut x, &ar_buf, 1.0);
            }
        }

        // 8. Final RMSNorm + TP=4 chunked lm_head + global argmax.
        rms_norm_f32(&x, &self.weights.final_norm, eps, &mut h_norm);
        {
            let dst = self.buf_hid.as_u16_mut(dim);
            for i in 0..dim {
                dst[i] = f32_to_bf16(h_norm[i]);
            }
        }
        self.buf_hid.flush()?;

        let v_base = self.rank * GLM53_VOCAB_TP4_RAW;
        let (mut best_id, mut best_val) = (v_base as u32, f32::NEG_INFINITY);
        for ch in 0..GLM53_VOCAB_CHUNKS {
            let cmd = self.db.cmds.lm_head_tp4.clone();
            exec_proj(
                &mut self.db,
                &mut self.buf_tbl,
                self.buf_hid.phy,
                &self.weights.lm_head[ch],
                self.buf_logits.phy,
                &cmd,
                false,
            )?;
            self.buf_logits.invalidate()?;
            let row_off = ch * GLM53_VOCAB_CHUNK;
            let valid = GLM53_VOCAB_CHUNK.min(GLM53_VOCAB_TP4_RAW.saturating_sub(row_off));
            let logits = &self.buf_logits.as_u16_mut(GLM53_VOCAB_CHUNK)[..valid];
            argmax_bf16(logits, v_base + row_off, &mut best_id, &mut best_val);
        }
        let (global_id, _) = self.comm.all_gather_argmax(best_id, best_val)?;
        Ok(global_id)
    }
}
