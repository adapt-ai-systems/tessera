//! River-1 Base: 4-stream DS-mHC, hybrid SWA/MLA, short convs, Engram, LatentMoE.

pub mod attn;
pub mod engram;
pub mod mhc;
pub mod moe;
pub mod norm;
#[cfg(test)]
mod river1_test;
pub mod rope;

pub use attn::ssmax_table;
pub use engram::{EngramOp, River1Engram};
pub use moe::{Moe, RotatedMoe, Routed};
pub use norm::{GatedNorm, NormOp};
pub use rope::RopeOp;

use attn::{AttnCache, River1Attn, ShortConv};
use mhc::{River1FinalMhc, River1Mhc};
use moe::{FfnBranch, declare_shared};
use rope::PartialRope;
use tessera_models_core::shared::{Stack, Steps, Swiglu, cat, part, port, rows};
use tessera_trace::DimName::*;
use tessera_trace::{
    Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Graph, Kept, Linear, Model, PathSeg,
    Port, Role, Size, Tensor, TensorType, pick, step_ports_with,
};

pub(crate) const HC: DimName = DimName::named("Hc");
pub(crate) const HC_MAP: DimName = DimName::named("HcMap");
pub(crate) const HC_SCALE: DimName = DimName::named("HcScale");
pub(crate) const GATED_RANK: DimName = DimName::named("GatedRank");
pub(crate) const LOCAL_KV: DimName = DimName::named("LocalKv");
pub(crate) const MLA_HEADS: DimName = DimName::named("MlaHeads");
pub(crate) const MLA_KV: DimName = DimName::named("MlaKv");
pub(crate) const MLA_DIM: DimName = DimName::named("MlaDim");
pub(crate) const MLA_LATENT: DimName = DimName::named("MlaLatent");
pub(crate) const SSMAX_POS: DimName = DimName::named("SsmaxPos");
pub(crate) const CONV_K: DimName = DimName::named("ConvK");
pub(crate) const CONV_HIST: DimName = DimName::named("ConvHist");
pub(crate) const LATENT_DIM: DimName = DimName::named("LatentDim");
pub(crate) const SHARED_FFN: DimName = DimName::named("SharedFfn");
pub(crate) const DENSE_FFN: DimName = DimName::named("DenseFfn");
pub(crate) const ENGRAM_DIM: DimName = DimName::named("EngramDim");
pub(crate) const ENGRAM_LAYERS: DimName = DimName::named("EngramLayers");

/// Attention and rotary geometry parameters.
#[derive(Clone, Debug)]
pub struct AttnCfg {
    pub local_kv_heads: u64,
    pub global_kv_heads: u64,
    pub sliding_window: u64,
    pub global_every: u64,
    pub final_layer_global: bool,
    pub global_mla_projected: bool,
    pub mla_latent_dim: u64,
    pub mla_kv_heads: u64,
    pub mla_head_dim: u64,
    pub global_ssmax: bool,
    pub global_ssmax_clipped: bool,
    pub rope_theta: f32,
    pub rotary_dim: u64,
    pub rope_on_global: bool,
    pub qk_norm_eps: f32,
    pub qk_mult: f32,
    pub xsa_eps: f32,
    pub short_conv_kernel: u64,
}

/// DS-mHC residual stream parameters.
#[derive(Clone, Debug)]
pub struct MhcCfg {
    pub streams: u64,
    pub sinkhorn_iters: u64,
    pub eps: f32,
    pub pre_simplex: bool,
    pub post_softcap: Option<f32>,
    pub pre_softcap: Option<f32>,
}

/// LatentMoE and shared expert parameters.
#[derive(Clone, Debug)]
pub struct MoeCfg {
    pub experts: u64,
    pub top_k: u64,
    pub latent_dim: u64,
    pub num_shared: u64,
    pub shared_ffn: u64,
    pub dense_layers: u64,
    pub dense_ffn: u64,
    pub fp32_router_layers: u64,
    pub combine_sum: f32,
    pub combine_eps: f32,
}

/// Host Engram configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramCfg {
    pub dim: u64,
    pub heads: u64,
    pub max_ngram: u64,
    pub layers: Vec<u64>,
    pub table_rows: Vec<(u64, u64)>,
    pub smooth_gate: bool,
}

impl EngramCfg {
    /// Flattened width per Engram layer (`(max_ngram - 1) * heads * dim`).
    pub fn layer_dim(&self) -> u64 {
        self.max_ngram.saturating_sub(1) * self.heads * self.dim
    }
}

/// Full River-1 model configuration.
#[derive(Clone, Debug)]
pub struct Config {
    pub stack: Stack,
    pub attn: AttnCfg,
    pub mhc: MhcCfg,
    pub moe: MoeCfg,
    pub layer_norm_eps: f32,
    pub gated_norm_rank: u64,
    pub gated_norm_sites: Vec<String>,
    pub engram: Option<EngramCfg>,
}

impl Config {
    /// River-1 Base (2.66T) at released sizes.
    pub fn river1_base(max_seqs: u64, max_context: u64) -> Self {
        Self {
            stack: Stack::sized([128_256, 8192, 62, 64, 128, 2048], max_seqs, max_context),
            attn: AttnCfg {
                local_kv_heads: 16,
                global_kv_heads: 8,
                sliding_window: 2048,
                global_every: 4,
                final_layer_global: true,
                global_mla_projected: true,
                mla_latent_dim: 512,
                mla_kv_heads: 32,
                mla_head_dim: 128,
                global_ssmax: true,
                global_ssmax_clipped: true,
                rope_theta: 10_000.0,
                rotary_dim: 64,
                rope_on_global: false,
                qk_norm_eps: 1e-6,
                qk_mult: 1.3,
                xsa_eps: 1e-6,
                short_conv_kernel: 4,
            },
            mhc: MhcCfg {
                streams: 4,
                sinkhorn_iters: 20,
                eps: 1e-6,
                pre_simplex: true,
                post_softcap: Some(3.0),
                pre_softcap: None,
            },
            moe: MoeCfg {
                experts: 1536,
                top_k: 16,
                latent_dim: 4096,
                num_shared: 2,
                shared_ffn: 4096,
                dense_layers: 0,
                dense_ffn: 4096,
                fp32_router_layers: 1,
                combine_sum: 2.5,
                combine_eps: 1e-9,
            },
            layer_norm_eps: 1e-5,
            gated_norm_rank: 128,
            gated_norm_sites: vec![
                "embedding".into(),
                "attention".into(),
                "mlp".into(),
                "readout".into(),
            ],
            engram: Some(EngramCfg {
                dim: 160,
                heads: 8,
                max_ngram: 4,
                layers: vec![1, 30],
                table_rows: vec![(1, 733_337_300), (30, 733_351_712)],
                smooth_gate: true,
            }),
        }
    }

    /// Four-layer compact config covering local SWA, global MLA, and MoE.
    pub fn small() -> Self {
        let base = Self::river1_base(2, 16);
        Self {
            stack: Stack::sized([64, 64, 4, 4, 16, 128], 2, 16),
            attn: AttnCfg {
                local_kv_heads: 2,
                global_kv_heads: 2,
                sliding_window: 4,
                global_every: 4,
                mla_latent_dim: 16,
                mla_kv_heads: 2,
                mla_head_dim: 16,
                rotary_dim: 8,
                ..base.attn
            },
            mhc: MhcCfg {
                sinkhorn_iters: 4,
                ..base.mhc
            },
            moe: MoeCfg {
                experts: 8,
                top_k: 2,
                latent_dim: 128,
                num_shared: 2,
                shared_ffn: 32,
                dense_layers: 0,
                dense_ffn: 32,
                ..base.moe
            },
            gated_norm_rank: 16,
            engram: None,
            ..base
        }
    }

    pub fn is_global(&self, layer: usize) -> bool {
        (layer as u64 + 1).is_multiple_of(self.attn.global_every)
            || (self.attn.final_layer_global && layer as u64 + 1 == self.stack.layers)
    }

    pub fn is_mla(&self, layer: usize) -> bool {
        self.attn.global_mla_projected && self.is_global(layer)
    }

    pub fn is_dense(&self, layer: usize) -> bool {
        (layer as u64) < self.moe.dense_layers
    }

    pub fn layer_heads(&self, layer: usize) -> u64 {
        if self.is_mla(layer) {
            self.stack.hidden / self.attn.mla_head_dim
        } else {
            self.stack.heads
        }
    }

    pub fn layer_kv_heads(&self, layer: usize) -> u64 {
        if self.is_mla(layer) {
            self.attn.mla_kv_heads
        } else if self.is_global(layer) {
            self.attn.global_kv_heads
        } else {
            self.attn.local_kv_heads
        }
    }

    pub fn layer_rotary(&self, layer: usize) -> u64 {
        if !self.is_global(layer) || self.attn.rope_on_global {
            self.attn.rotary_dim
        } else {
            0
        }
    }

    pub fn has_gated_norm(&self, site: &str) -> bool {
        self.gated_norm_sites.iter().any(|s| s == site)
    }

    pub fn engram_slot(&self, layer: usize) -> Option<usize> {
        self.engram
            .as_ref()
            .and_then(|e| e.layers.iter().position(|&id| id as usize == layer))
    }

    pub fn dims(&self) -> Vec<Dim> {
        let m = self.mhc.streams;
        let mla_heads = self.stack.hidden / self.attn.mla_head_dim;
        let mut own = vec![
            (HC, m),
            (HC_MAP, 2 * m + m * m),
            (HC_SCALE, 3),
            (GATED_RANK, self.gated_norm_rank),
            (LOCAL_KV, self.attn.local_kv_heads),
            (MLA_HEADS, mla_heads),
            (MLA_KV, self.attn.mla_kv_heads),
            (MLA_DIM, self.attn.mla_head_dim),
            (MLA_LATENT, self.attn.mla_latent_dim),
            (SSMAX_POS, self.stack.max_context),
            (CONV_K, self.attn.short_conv_kernel),
            (CONV_HIST, self.attn.short_conv_kernel.saturating_sub(1)),
            (LATENT_DIM, self.moe.latent_dim),
            (SHARED_FFN, self.moe.shared_ffn),
            (DENSE_FFN, self.moe.dense_ffn),
            (Experts, self.moe.experts),
            (TopK, self.moe.top_k),
        ];
        if let Some(e) = &self.engram {
            own.push((ENGRAM_DIM, e.layer_dim()));
            own.push((ENGRAM_LAYERS, e.layers.len() as u64));
        }
        self.stack.dims(&own)
    }
}

/// One River-1 transformer layer.
pub struct Layer<R: Routed> {
    pub engram: Option<River1Engram>,
    pub attn: River1Attn,
    pub sconv_attn: ShortConv,
    pub mlp_mhc: River1Mhc,
    pub mlp_norm: GatedNorm,
    pub mlp: FfnBranch<R>,
    pub shared: Vec<Swiglu>,
    pub sconv_mlp: ShortConv,
}

/// Final readout collapse and gated RMSNorm.
pub(crate) struct FinalBlock {
    pub mhc: River1FinalMhc,
    pub norm: GatedNorm,
}

/// Complete River-1 model weights.
pub(crate) struct River1<R: Routed> {
    pub token_embed: Embed,
    pub embed: GatedNorm,
    pub ssmax: Option<Embed>,
    pub layers: Vec<Layer<R>>,
    pub final_block: FinalBlock,
    pub output_proj: Linear,
}

impl<R: Routed> River1<R> {
    pub fn declare(m: &Model, c: &Config) -> Self {
        let mut root = Vec::new();
        let token_embed = part(m, &mut root, "token_embed", &[Vocab.into(), Hidden.into()]);
        root.push(PathSeg::Field("embed".into()));
        let embed = GatedNorm::declare(m, &mut root, c.has_gated_norm("embedding"));
        root.pop();
        let ssmax = c
            .attn
            .global_ssmax
            .then(|| part(m, &mut root, "ssmax", &[SSMAX_POS.into(), 1u64.into()]));

        let mut layers = Vec::with_capacity(c.stack.layers as usize);
        for l in 0..c.stack.layers as usize {
            let mut p = vec![PathSeg::Field("layers".into()), PathSeg::Index(l as u32)];
            let engram = c.engram_slot(l).map(|_| {
                p.push(PathSeg::Field("engram".into()));
                let e = River1Engram::declare(m, &mut p, c);
                p.pop();
                e
            });
            p.push(PathSeg::Field("attn".into()));
            let attn = River1Attn::declare(m, &mut p, c, l);
            p.pop();
            p.push(PathSeg::Field("sconv_attn".into()));
            let sconv_attn = ShortConv::declare(m, &mut p, Hidden.into());
            p.pop();

            p.push(PathSeg::Field("mlp".into()));
            p.push(PathSeg::Field("mhc".into()));
            let mlp_mhc = River1Mhc::declare(m, &mut p);
            p.pop();
            let mlp_norm = GatedNorm::declare(m, &mut p, c.has_gated_norm("mlp"));
            let mlp = FfnBranch::declare(m, &mut p, c.is_dense(l));
            p.pop();

            let shared = if c.is_dense(l) {
                Vec::new()
            } else {
                declare_shared(m, &mut p, c.moe.num_shared as usize)
            };
            p.push(PathSeg::Field("sconv_mlp".into()));
            let sconv_mlp = ShortConv::declare(m, &mut p, Hidden.into());
            p.pop();

            layers.push(Layer {
                engram,
                attn,
                sconv_attn,
                mlp_mhc,
                mlp_norm,
                mlp,
                shared,
                sconv_mlp,
            });
        }

        root.push(PathSeg::Field("final".into()));
        root.push(PathSeg::Field("mhc".into()));
        let fmhc = River1FinalMhc::declare(m, &mut root);
        root.pop();
        let fnorm = GatedNorm::declare(m, &mut root, c.has_gated_norm("readout"));
        root.pop();
        let output_proj = part(m, &mut root, "output_proj", &[Hidden.into(), Vocab.into()]);

        Self {
            token_embed,
            embed,
            ssmax,
            layers,
            final_block: FinalBlock {
                mhc: fmhc,
                norm: fnorm,
            },
            output_proj,
        }
    }
}

struct LayerCache {
    attn: AttnCache,
    sconv_attn: Kept,
    sconv_mlp: Kept,
}

fn make_caches(m: &Model, c: &Config) -> Vec<LayerCache> {
    let mut out = Vec::with_capacity(c.stack.layers as usize);
    let hid_conv = TensorType::new([Seqs, CONV_HIST, Hidden], DType::F32);
    for l in 0..c.stack.layers as usize {
        let (kv_ty, conv_kv_ty) = if c.is_mla(l) {
            (
                TensorType::new([Seqs, Context, MLA_KV, MLA_DIM], DType::F32),
                TensorType::new([Seqs, CONV_HIST, MLA_LATENT], DType::F32),
            )
        } else {
            (
                TensorType::new([Seqs, Context, LOCAL_KV, HeadDim], DType::F32),
                TensorType::new(
                    vec![Seqs.into(), CONV_HIST.into(), LOCAL_KV * HeadDim],
                    DType::F32,
                ),
            )
        };
        out.push(LayerCache {
            attn: AttnCache {
                k: m.kept(kv_ty.clone()),
                v: m.kept(kv_ty),
                sconv_kv: m.kept(conv_kv_ty),
            },
            sconv_attn: m.kept(hid_conv.clone()),
            sconv_mlp: m.kept(hid_conv.clone()),
        });
    }
    out
}

fn run_model<R: Routed>(
    m: &Model,
    c: &Config,
    w: &River1<R>,
    tokens: &Tensor,
    positions: &Tensor,
    ple: Option<&Tensor>,
    step: Option<(&Tensor, &[LayerCache])>,
) -> Tensor {
    let lead: Vec<DimExpr> = match step {
        Some(_) => vec![Rows.into()],
        None => rows([]),
    };
    let axis = lead.len() as u32;
    let rope = PartialRope;
    let [logits] = m.composite(Composite::Model, || {
        let ssmax = w.ssmax.as_ref().map(|tbl| m.embed(positions, tbl));
        let emb = w
            .embed
            .apply(&m.embed(tokens, &w.token_embed), c.layer_norm_eps);
        let mut x = emb
            .reshape(cat(&lead, [1u64.into(), Hidden.into()]))
            .expand(axis, HC);

        for (l, layer) in w.layers.iter().enumerate() {
            let [next] = m.composite(Composite::Layer, || {
                let mut cur = x.clone();
                if let (Some(slot), Some(eng), Some(ple_t)) = (c.engram_slot(l), &layer.engram, ple)
                {
                    let off = slot as u64 * c.engram.as_ref().expect("engram").layer_dim();
                    let raw = ple_t.slice(axis, off, ENGRAM_DIM);
                    cur = eng.apply(c, &cur, &raw, &lead);
                }

                let attn_mhc = layer.attn.mhc.pre(&cur, &lead, c.layer_norm_eps, &c.mhc);
                let attn_step = step.map(|(sl, cs)| (sl, &cs[l].attn));
                let [branch] = m.composite(Composite::Attention, || {
                    [layer.attn.apply(
                        m,
                        c,
                        l,
                        &attn_mhc.read,
                        positions,
                        ssmax.as_ref(),
                        &rope,
                        &lead,
                        attn_step,
                    )]
                });
                let sa_step = step.map(|(sl, cs)| (&cs[l].sconv_attn, [sl, positions]));
                let branch = layer.sconv_attn.apply(&branch, sa_step);
                let mid = attn_mhc.merge(&cur, &branch, &lead);

                let mlp_mhc = layer.mlp_mhc.pre(&mid, &lead, c.layer_norm_eps, &c.mhc);
                let h = layer.mlp_norm.apply(&mlp_mhc.read, c.layer_norm_eps);
                let kind = if c.is_dense(l) {
                    Composite::Mlp
                } else {
                    Composite::Moe
                };
                let [mut y] = m.composite(kind, || [layer.mlp.apply(m, c, &h)]);
                for sh in &layer.shared {
                    y = y.add(&sh.eval(&h));
                }
                let sm_step = step.map(|(sl, cs)| (&cs[l].sconv_mlp, [sl, positions]));
                let y = layer.sconv_mlp.apply(&y, sm_step);
                [mlp_mhc.merge(&mid, &y, &lead)]
            });
            x = next;
        }

        let collapsed = w.final_block.mhc.apply(&x, &lead, c.layer_norm_eps, &c.mhc);
        let normed = w.final_block.norm.apply(&collapsed, c.layer_norm_eps);
        [normed.matmul(&w.output_proj)]
    });
    logits
}

impl Config {
    fn engram_port(&self, lead: &[DimName]) -> Option<Port> {
        self.engram.as_ref()?;
        let shape: Vec<DimExpr> = lead
            .iter()
            .copied()
            .map(DimExpr::from)
            .chain([ENGRAM_LAYERS * ENGRAM_DIM])
            .collect();
        Some(port(Role::Ple, shape, DType::F32))
    }
}

/// Whole-sequence forward graph.
pub fn program<R: Routed>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w = River1::<R>::declare(&m, c);
    let mut ports = vec![
        port(Role::Tokens, [Seqs, Context], DType::U32),
        port(Role::Positions, [Seqs, Context], DType::U32),
    ];
    ports.extend(c.engram_port(&[Seqs, Context]));
    let mut ins = m.entry_many(EntryKind::Forward, &ports).into_iter();
    let tokens = ins.next().expect("tokens");
    let positions = ins.next().expect("positions");
    let ple = c.engram.as_ref().map(|_| ins.next().expect("ple"));
    let logits = run_model(&m, c, &w, &tokens, &positions, ple.as_ref(), None);
    m.finish([(Role::Logits, &logits)])
}

/// Ragged step graph with KV and short-conv kept caches.
pub fn stepper<R: Routed>(c: &Config) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.stack.max_context),
    });
    let m = Model::new(dims);
    let w = River1::<R>::declare(&m, c);
    let masked = c.stack.steps == Steps::Masked;
    let ([tokens, positions, slots], ple, allowed) =
        step_ports_with(&m, masked, c.engram_port(&[Rows]));
    let caches = make_caches(&m, c);
    let logits = run_model(
        &m,
        c,
        &w,
        &tokens,
        &positions,
        ple.as_ref(),
        Some((&slots, &caches)),
    );
    pick(&m, &logits, allowed.as_ref(), None)
}
