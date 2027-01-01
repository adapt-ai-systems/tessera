//! Attention-path slices `(a)` MLA+SSMax, `(b)` XSA+gate, `(c)` short convs.

use super::mhc::River1Mhc;
use super::norm::{GatedNorm, NormOp};
use super::rope::RopeOp;
use super::{CONV_K, Config, LOCAL_KV, MLA_DIM, MLA_HEADS, MLA_KV, MLA_LATENT};
use tessera_models_core::shared::{cat, part};
use tessera_trace::DimName::*;
use tessera_trace::{Act, DimExpr, Kept, Linear, Mask, Model, PathSeg, Taps, Tensor};

/// SSMax denominator length from River-1.
const SSMAX_LENGTH: f32 = 2048.0;
/// SSMax tenth-root exponent from River-1.
const SSMAX_EXPONENT: f32 = 0.1;
/// SSMax clip divisor from River-1.
const SSMAX_CLIP_DIV: f32 = 3.0;

/// Precomputes `[max_pos, 1]` SSMax query scales for positions `0..max_pos`.
pub fn ssmax_table(max_pos: usize, clipped: bool) -> Vec<f32> {
    let mut out = Vec::with_capacity(max_pos);
    for p in 0..max_pos {
        let base = 1.0f32 + (p as f32 + 1.0) / SSMAX_LENGTH;
        let scale = if clipped {
            (base / SSMAX_CLIP_DIV).powf(SSMAX_EXPONENT).max(1.0)
        } else {
            base.powf(SSMAX_EXPONENT)
        };
        out.push(scale);
    }
    out
}

/// Four-tap causal depthwise conv (chronological taps).
pub struct ShortConv {
    pub weight: Taps,
}

impl ShortConv {
    pub(crate) fn declare(m: &Model, p: &mut Vec<PathSeg>, width: DimExpr) -> Self {
        Self {
            weight: part(m, p, "weight", &[width, CONV_K.into()]),
        }
    }

    /// Applies causal depthwise conv over sequences or step rows.
    pub(crate) fn apply(&self, x: &Tensor, step: Option<(&Kept, [&Tensor; 2])>) -> Tensor {
        match step {
            None => x.conv(&self.weight),
            Some((state, ids)) => x.conv_rows(&self.weight, 1, state, ids),
        }
    }
}

/// KV projection branch: global projected-MLA or local SWA GQA.
pub enum KvBranch {
    Mla {
        w_c: Linear,
        sconv_c: ShortConv,
        w_k: Linear,
        w_v: Linear,
    },
    Local {
        w_k: Linear,
        sconv_k: ShortConv,
        w_v: Linear,
    },
}

/// Per-layer attention weights (local SWA GQA or global projected-MLA).
pub struct River1Attn {
    pub mhc: River1Mhc,
    pub norm: GatedNorm,
    pub w_q: Linear,
    pub kv: KvBranch,
    pub attn_gate: Linear,
    pub w_o: Linear,
}

impl River1Attn {
    pub(crate) fn declare(m: &Model, p: &mut Vec<PathSeg>, c: &Config, layer: usize) -> Self {
        let is_mla = c.is_mla(layer);
        assert!(
            is_mla || !c.is_global(layer) || c.attn.global_kv_heads == c.attn.local_kv_heads,
            "non-MLA global layers require global_kv_heads == local_kv_heads"
        );
        let h: DimExpr = Hidden.into();
        let (heads, hd): (DimExpr, DimExpr) = if is_mla {
            (MLA_HEADS.into(), MLA_DIM.into())
        } else {
            (Heads.into(), HeadDim.into())
        };
        let q_out = heads.clone() * hd.clone();

        p.push(PathSeg::Field("mhc".into()));
        let mhc = River1Mhc::declare(m, p);
        p.pop();

        let norm = GatedNorm::declare(m, p, c.has_gated_norm("attention"));
        let w_q = part(m, p, "w_q", &[h.clone(), q_out.clone()]);
        let kv = if is_mla {
            let lat: DimExpr = MLA_LATENT.into();
            let kv_w = MLA_KV * MLA_DIM;
            let w_c = part(m, p, "w_c", &[h.clone(), lat.clone()]);
            p.push(PathSeg::Field("sconv_c".into()));
            let sconv_c = ShortConv::declare(m, p, lat.clone());
            p.pop();
            let w_k = part(m, p, "w_k", &[lat.clone(), kv_w.clone()]);
            let w_v = part(m, p, "w_v", &[lat, kv_w]);
            KvBranch::Mla {
                w_c,
                sconv_c,
                w_k,
                w_v,
            }
        } else {
            let kv_w = LOCAL_KV * HeadDim;
            let w_k = part(m, p, "w_k", &[h.clone(), kv_w.clone()]);
            p.push(PathSeg::Field("sconv_k".into()));
            let sconv_k = ShortConv::declare(m, p, kv_w.clone());
            p.pop();
            let w_v = part(m, p, "w_v", &[h.clone(), kv_w]);
            KvBranch::Local { w_k, sconv_k, w_v }
        };
        let attn_gate = part(m, p, "attn_gate", &[h.clone(), heads]);
        let w_o = part(m, p, "w_o", &[q_out, h]);
        Self {
            mhc,
            norm,
            w_q,
            kv,
            attn_gate,
            w_o,
        }
    }

    /// Runs attention for `layer` in forward or ragged step mode.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply(
        &self,
        m: &Model,
        c: &Config,
        layer: usize,
        read: &Tensor,
        positions: &Tensor,
        ssmax: Option<&Tensor>,
        rope: &dyn RopeOp,
        lead: &[DimExpr],
        step: Option<(&Tensor, &AttnCache)>,
    ) -> Tensor {
        let x = self.norm.apply(read, c.layer_norm_eps);
        let is_global = c.is_global(layer);
        let is_mla = c.is_mla(layer);
        assert!(
            is_mla || !is_global || c.attn.global_kv_heads == c.attn.local_kv_heads,
            "non-MLA global layers require global_kv_heads == local_kv_heads"
        );
        let (heads_d, kv_d, hd_d, hd_u64, group): (DimExpr, DimExpr, DimExpr, u64, u64) = if is_mla
        {
            (
                MLA_HEADS.into(),
                MLA_KV.into(),
                MLA_DIM.into(),
                c.attn.mla_head_dim,
                c.layer_heads(layer) / c.layer_kv_heads(layer),
            )
        } else {
            (
                Heads.into(),
                LOCAL_KV.into(),
                HeadDim.into(),
                c.stack.head_dim,
                c.layer_heads(layer) / c.layer_kv_heads(layer),
            )
        };
        let rot = c.layer_rotary(layer);
        let conv_step = step.map(|(sl, ca)| (&ca.sconv_kv, [sl, positions]));

        let q_raw = x
            .matmul(&self.w_q)
            .reshape(cat(lead, [heads_d.clone(), hd_d.clone()]));
        let (k_raw, v_raw) = match &self.kv {
            KvBranch::Mla {
                w_c,
                sconv_c,
                w_k,
                w_v,
            } => {
                let lat = sconv_c.apply(&x.matmul(w_c), conv_step);
                let k = lat
                    .matmul(w_k)
                    .reshape(cat(lead, [kv_d.clone(), hd_d.clone()]));
                let v = lat
                    .matmul(w_v)
                    .reshape(cat(lead, [kv_d.clone(), hd_d.clone()]));
                (k, v)
            }
            KvBranch::Local { w_k, sconv_k, w_v } => {
                let k_c = sconv_k.apply(&x.matmul(w_k), conv_step);
                let k = k_c.reshape(cat(lead, [kv_d.clone(), hd_d.clone()]));
                let v = x
                    .matmul(w_v)
                    .reshape(cat(lead, [kv_d.clone(), hd_d.clone()]));
                (k, v)
            }
        };

        let q_norm = q_raw.rms(c.attn.qk_norm_eps);
        let k_norm = k_raw.rms(c.attn.qk_norm_eps);
        let q_rot = if rot > 0 {
            rope.apply(&q_norm, positions, rot, c.attn.rope_theta, lead)
        } else {
            q_norm
        };
        let k = if rot > 0 {
            rope.apply(&k_norm, positions, rot, c.attn.rope_theta, lead)
        } else {
            k_norm
        };
        let mut q = q_rot.scale(c.attn.qk_mult);
        if is_global && c.attn.global_ssmax {
            let sc = ssmax.expect("ssmax scale table");
            let r = lead.len() as u32;
            let to: Vec<u32> = [r].into_iter().chain(0..r).chain([r + 1]).collect();
            let back: Vec<u32> = (1..=r).chain([0, r + 1]).collect();
            let sc_exp = sc.reshape(cat(lead, [1u64.into()])).expand(r, hd_d.clone());
            q = q.permute(&to).mul(&sc_exp).permute(&back);
        }

        let scale = 1.0 / (hd_u64 as f32).sqrt();
        let mask = if is_global {
            Mask::Causal
        } else {
            Mask::Back(c.attn.sliding_window.saturating_sub(1))
        };
        let y = match step {
            None => m.attend(mask, scale, [&q, &k, &v_raw], None),
            Some((sl, ca)) => {
                let k_all = k.append(&ca.k, [sl, positions]);
                let v_all = v_raw.append(&ca.v, [sl, positions]);
                m.attend_rows(mask, scale, [&q, &k_all, &v_all], [sl, positions], None)
            }
        };

        // Exclusive self-attention and per-head 2*sigmoid gate.
        let r = lead.len() as u32;
        let xsa = apply_xsa(
            &y,
            &v_raw,
            lead,
            [kv_d, heads_d.clone(), hd_d.clone()],
            (group, hd_u64, c.attn.xsa_eps),
        );
        let gate = x
            .matmul(&self.attn_gate)
            .act(Act::Sigmoid)
            .scale(2.0)
            .reshape(cat(lead, [heads_d.clone(), 1u64.into()]))
            .expand(r + 1, hd_d.clone());
        xsa.mul(&gate)
            .reshape(cat(lead, [heads_d * hd_d]))
            .matmul(&self.w_o)
    }
}

/// Removes each token's own-value component via normalized projection.
pub(crate) fn apply_xsa(
    y: &Tensor,
    v: &Tensor,
    lead: &[DimExpr],
    [kv_d, heads_d, hd_d]: [DimExpr; 3],
    (group, hd_u64, eps): (u64, u64, f32),
) -> Tensor {
    let r = lead.len() as u32;
    let unit_kv = v.rms(eps / hd_u64 as f32);
    let unit = if group > 1 {
        unit_kv
            .reshape(cat(lead, [kv_d, 1u64.into(), hd_d.clone()]))
            .expand(r + 1, group)
            .reshape(cat(lead, [heads_d.clone(), hd_d.clone()]))
    } else {
        unit_kv
    };
    let coeff = y
        .mul(&unit)
        .mean(r + 1)
        .reshape(cat(lead, [heads_d, 1u64.into()]))
        .expand(r + 1, hd_d);
    let along = coeff.mul(&unit);
    y.add(&along.scale(-1.0))
}

/// Per-layer kept step caches for KV and `sconv_kv`.
pub(crate) struct AttnCache {
    pub k: Kept,
    pub v: Kept,
    pub sconv_kv: Kept,
}
