//! Four-stream DS-mHC residual controllers for River-1.

use super::{HC, HC_MAP, HC_SCALE, MhcCfg};
use tessera_models_core::shared::{cat, hc_post, part};
use tessera_trace::DimName::Hidden;
use tessera_trace::{
    Act, DType, DimExpr, Linear, Model, PathSeg, Shape, Tensor, TensorType, Vector,
};

/// Algebraic softcap `z / sqrt(1 + (z / cap)^2)`.
pub(crate) fn softcap(z: Tensor, cap: Option<f32>) -> Tensor {
    let Some(c) = cap else {
        return z;
    };
    let u = z.scale(c.recip());
    let inv = u.mul(&u).shift(1.0).act(Act::Rsqrt);
    z.mul(&inv)
}

fn sinkhorn_row(x: &Tensor, eps: f32) -> Tensor {
    let last = x.ty().rank() as u32 - 1;
    let pad = x.slice(last, 0u64, 1u64).scale(0.0).shift(eps);
    x.concat(&pad).unit_sum().slice(last, 0u64, HC)
}

/// Precomputed mHC stream read, post gate, and transport matrix.
pub(crate) struct MhcStep {
    pub read: Tensor,
    post: Tensor,
    comb_t: Tensor,
}

impl MhcStep {
    /// Transports `x` by `comb_t` and injects `post * branch`.
    pub(crate) fn merge(&self, x: &Tensor, branch: &Tensor, lead: &[DimExpr]) -> Tensor {
        let axis = lead.len() as u32;
        let swap: Vec<u32> = (0..axis).chain([axis + 1, axis]).collect();
        let transported = self.comb_t.matmul_rows(&x.permute(&swap));
        hc_post(&transported, branch, &self.post, lead, HC)
    }
}

/// Per-branch 4-stream DS-mHC controller weights.
pub struct River1Mhc {
    pub projection: Linear,
    pub scale: Vector,
    pub pre_bias: Vector,
    pub post_bias: Vector,
    pub residual_bias: Tensor,
}

impl River1Mhc {
    pub(crate) fn declare(m: &Model, p: &mut Vec<PathSeg>) -> Self {
        p.push(PathSeg::Field("residual_bias".into()));
        let residual_bias = m.weight(
            p,
            TensorType::new(Shape(vec![HC.into(), HC.into()]), DType::F32),
        );
        p.pop();
        Self {
            projection: part(m, p, "projection", &[HC * Hidden, HC_MAP.into()]),
            scale: part(m, p, "scale", &[HC_SCALE.into()]),
            pre_bias: part(m, p, "pre_bias", &[HC.into()]),
            post_bias: part(m, p, "post_bias", &[HC.into()]),
            residual_bias,
        }
    }

    /// Computes stream read, post gate, and transport matrix from `x`.
    pub(crate) fn pre(&self, x: &Tensor, lead: &[DimExpr], norm_eps: f32, cfg: &MhcCfg) -> MhcStep {
        let axis = lead.len() as u32;
        let flat = x.reshape(cat(lead, [HC * Hidden]));
        let mixes = flat.rms(norm_eps).matmul(&self.projection);
        let sc = self.scale.stored().scale(1.0);
        let s0 = sc.slice(0, 0u64, 1u64).expand(0, HC);
        let s1 = sc.slice(0, 1u64, 1u64).expand(0, HC);
        let s2 = sc.slice(0, 2u64, 1u64).expand(0, HC * HC);

        let pre_logits = mixes
            .slice(axis, 0u64, HC)
            .mul(&s0)
            .add_vector(&self.pre_bias);
        let pre = if cfg.pre_simplex {
            pre_logits.softmax()
        } else {
            softcap(pre_logits, cfg.pre_softcap)
                .act(Act::Sigmoid)
                .shift(cfg.eps)
        };

        let post_logits = mixes
            .slice(axis, cfg.streams, HC)
            .mul(&s1)
            .add_vector(&self.post_bias);
        let post = softcap(post_logits, cfg.post_softcap)
            .act(Act::Sigmoid)
            .scale(2.0);

        let rb = self.residual_bias.reshape(vec![HC * HC]);
        let mut comb = mixes
            .slice(axis, 2 * cfg.streams, HC * HC)
            .mul(&s2)
            .add(&rb)
            .reshape(cat(lead, [HC.into(), HC.into()]))
            .softmax()
            .shift(cfg.eps);
        let swap: Vec<u32> = (0..axis).chain([axis + 1, axis]).collect();
        comb = sinkhorn_row(&comb.permute(&swap), cfg.eps);
        for _ in 1..cfg.sinkhorn_iters {
            comb = sinkhorn_row(&comb.permute(&swap), cfg.eps);
            comb = sinkhorn_row(&comb.permute(&swap), cfg.eps);
        }

        let read = x.mix(axis, &pre);
        MhcStep {
            read,
            post,
            comb_t: comb,
        }
    }
}

/// Final readout collapse of 4 residual streams `[.., 4, H] -> [.., H]`.
pub(crate) struct River1FinalMhc {
    pub projection: Linear,
    pub scale: Vector,
    pub bias: Vector,
}

impl River1FinalMhc {
    pub(crate) fn declare(m: &Model, p: &mut Vec<PathSeg>) -> Self {
        Self {
            projection: part(m, p, "projection", &[HC * Hidden, HC.into()]),
            scale: part(m, p, "scale", &[1u64.into()]),
            bias: part(m, p, "bias", &[HC.into()]),
        }
    }

    /// Collapses 4-stream state into one hidden row per token.
    pub(crate) fn apply(
        &self,
        x: &Tensor,
        lead: &[DimExpr],
        norm_eps: f32,
        cfg: &MhcCfg,
    ) -> Tensor {
        let axis = lead.len() as u32;
        let flat = x.reshape(cat(lead, [HC * Hidden]));
        let s0 = self.scale.stored().expand(0, HC);
        let logits = flat
            .rms(norm_eps)
            .matmul(&self.projection)
            .mul(&s0)
            .add_vector(&self.bias);
        let pre = if cfg.pre_simplex {
            logits.softmax()
        } else {
            softcap(logits, cfg.pre_softcap)
                .act(Act::Sigmoid)
                .shift(cfg.eps)
        };
        x.mix(axis, &pre)
    }
}
