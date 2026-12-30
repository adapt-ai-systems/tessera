//! GLM-5.3 configuration and KV cache buffers.

use super::doorbell::{
    GLM53_DENSE_LAYERS, GLM53_EXPERTS, GLM53_HEADS, GLM53_HIDDEN, GLM53_IDX_DIM, GLM53_IDX_HEADS,
    GLM53_IDX_KEEP, GLM53_KV_LATENT, GLM53_MOE_INNER, GLM53_NOPE, GLM53_Q_LATENT, GLM53_ROPE,
    GLM53_TOPK, GLM53_TOTAL_LAYERS, GLM53_V_HEAD_DIM, GLM53_VOCAB_RAW,
};
use serde_json::Value;

/// Expert slots per MoE layer (`256` routed + `1` shared).
pub const GLM53_TOTAL_EXPERT_SLOTS: usize = GLM53_EXPERTS + 1;
pub(crate) const GLM53_SHARED_SLOT: usize = GLM53_EXPERTS;

/// Byte strides per TP=4 expert slot (`hidden=6144, moe_inner=512`, 4.
pub const EXPERT_GU_W_BYTES: usize = (2 * GLM53_MOE_INNER) * (GLM53_HIDDEN / 2);
pub const EXPERT_GU_S_BYTES: usize = (2 * GLM53_MOE_INNER) * (GLM53_HIDDEN / 16);
pub const EXPERT_DN_W_BYTES: usize = GLM53_HIDDEN * (GLM53_MOE_INNER / 2);
pub const EXPERT_DN_S_BYTES: usize = GLM53_HIDDEN * (GLM53_MOE_INNER / 16);

/// Parsed GLM-5.3 model configuration.
#[derive(Clone, Debug)]
pub struct Glm53Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub n_layers: usize,
    pub dense_layers: usize,
    pub n_heads: usize,
    pub q_latent: usize,
    pub kv_latent: usize,
    pub nope: usize,
    pub rope: usize,
    pub v_head_dim: usize,
    pub dense_ffn: usize,
    pub moe_ffn: usize,
    pub n_routed_experts: usize,
    pub top_k: usize,
    pub n_shared_experts: usize,
    pub route_scale: f32,
    pub eps: f32,
    pub rope_theta: f32,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub index_topk_freq: usize,
    pub indexer_rope_interleave: bool,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
}

impl Default for Glm53Config {
    fn default() -> Self {
        Self {
            vocab_size: GLM53_VOCAB_RAW,
            hidden_size: GLM53_HIDDEN,
            n_layers: GLM53_TOTAL_LAYERS,
            dense_layers: GLM53_DENSE_LAYERS,
            n_heads: GLM53_HEADS,
            q_latent: GLM53_Q_LATENT,
            kv_latent: GLM53_KV_LATENT,
            nope: GLM53_NOPE,
            rope: GLM53_ROPE,
            v_head_dim: GLM53_V_HEAD_DIM,
            dense_ffn: 12_288,
            moe_ffn: 2048,
            n_routed_experts: GLM53_EXPERTS,
            top_k: GLM53_TOPK,
            n_shared_experts: 1,
            route_scale: 2.5,
            eps: 1e-5,
            rope_theta: 8.0e6,
            index_n_heads: GLM53_IDX_HEADS,
            index_head_dim: GLM53_IDX_DIM,
            index_topk: GLM53_IDX_KEEP,
            index_topk_freq: 4,
            indexer_rope_interleave: true,
            bos_token_id: 154_820,
            eos_token_id: 154_820,
            eos_token_ids: vec![154_820, 154_827, 154_829],
        }
    }
}

impl Glm53Config {
    /// Parses HuggingFace / ModelScope `config.json` with GLM-5.3 defaults.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let root: Value = serde_json::from_str(text).map_err(|e| format!("config json: {e}"))?;
        let v = root.get("text_config").unwrap_or(&root);
        let d = Self::default();
        let u = |k: &str, def: usize| v.get(k).and_then(Value::as_u64).map_or(def, |n| n as usize);
        let f = |k: &str, def: f32| v.get(k).and_then(Value::as_f64).map_or(def, |n| n as f32);
        let rope_theta = v
            .get("rope_theta")
            .and_then(Value::as_f64)
            .or_else(|| {
                v.get("rope_parameters")
                    .and_then(|rp| rp.get("rope_theta"))
                    .and_then(Value::as_f64)
            })
            .map_or(d.rope_theta, |n| n as f32);
        let eos_ids: Vec<u32> = match v.get("eos_token_id") {
            Some(Value::Number(n)) => vec![n.as_u64().unwrap_or(u64::from(d.eos_token_id)) as u32],
            Some(Value::Array(arr)) => {
                let v: Vec<u32> = arr
                    .iter()
                    .filter_map(Value::as_u64)
                    .map(|x| x as u32)
                    .collect();
                if v.is_empty() {
                    d.eos_token_ids.clone()
                } else {
                    v
                }
            }
            _ => d.eos_token_ids.clone(),
        };
        let eos = eos_ids[0];
        let bos = v
            .get("bos_token_id")
            .and_then(Value::as_u64)
            .map_or(d.bos_token_id, |n| n as u32);
        let indexer_rope_interleave = v
            .get("indexer_rope_interleave")
            .and_then(Value::as_bool)
            .unwrap_or(d.indexer_rope_interleave);

        Ok(Self {
            vocab_size: u("vocab_size", d.vocab_size),
            hidden_size: u("hidden_size", d.hidden_size),
            n_layers: u("num_hidden_layers", d.n_layers),
            dense_layers: u("first_k_dense_replace", d.dense_layers),
            n_heads: u("num_attention_heads", d.n_heads),
            q_latent: u("q_lora_rank", d.q_latent),
            kv_latent: u("kv_lora_rank", d.kv_latent),
            nope: u("qk_nope_head_dim", d.nope),
            rope: u("qk_rope_head_dim", d.rope),
            v_head_dim: u("v_head_dim", d.v_head_dim),
            dense_ffn: u("intermediate_size", d.dense_ffn),
            moe_ffn: u("moe_intermediate_size", d.moe_ffn),
            n_routed_experts: u("n_routed_experts", d.n_routed_experts),
            top_k: u("num_experts_per_tok", d.top_k),
            n_shared_experts: u("n_shared_experts", d.n_shared_experts),
            route_scale: f("routed_scaling_factor", d.route_scale),
            eps: f("rms_norm_eps", d.eps),
            rope_theta,
            index_n_heads: u("index_n_heads", d.index_n_heads),
            index_head_dim: u("index_head_dim", d.index_head_dim),
            index_topk: u("index_topk", d.index_topk),
            index_topk_freq: u("index_topk_freq", d.index_topk_freq),
            indexer_rope_interleave,
            bos_token_id: bos,
            eos_token_id: eos,
            eos_token_ids: eos_ids,
        })
    }

    /// Returns true if `id` is any configured stop/EOS token.
    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_token_ids.contains(&id)
    }

    /// Whether layer `l` runs its own sparse indexer (others.
    pub fn indexes(&self, l: usize) -> bool {
        if self.index_n_heads == 0 {
            return false;
        }
        l < self.dense_layers || (l + 1 - self.dense_layers).is_multiple_of(self.index_topk_freq)
    }
}

/// Per-layer compressed MLA KV cache (`[max_seq, 576] bf16`) and.
#[cfg(feature = "ax8860")]
pub struct Glm53KvCaches {
    pub kv: Vec<Vec<u16>>,
    pub idx_k: Vec<Vec<f32>>,
    pub last_picked: Option<Vec<usize>>,
}

#[cfg(feature = "ax8860")]
impl Glm53KvCaches {
    pub fn new(cfg: &Glm53Config, max_seq: usize) -> Self {
        let kv_stride = cfg.kv_latent + cfg.rope;
        let mut kv = Vec::with_capacity(cfg.n_layers);
        let mut idx_k = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            kv.push(vec![0u16; max_seq * kv_stride]);
            if cfg.indexes(l) {
                idx_k.push(vec![0.0f32; max_seq * cfg.index_head_dim]);
            } else {
                idx_k.push(Vec::new());
            }
        }
        Self {
            kv,
            idx_k,
            last_picked: None,
        }
    }

    pub fn reset(&mut self) {
        for v in &mut self.kv {
            v.fill(0);
        }
        for v in &mut self.idx_k {
            v.fill(0.0);
        }
        self.last_picked = None;
    }
}
