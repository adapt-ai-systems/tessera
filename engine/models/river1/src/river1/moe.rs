//! River-1 LatentMoE and shared SwiGLU experts.

use super::{Config, DENSE_FFN, LATENT_DIM, SHARED_FFN};
use tessera_models_core::shared::{CodedExperts, ExpertSet, PlainExperts, Swiglu, part};
use tessera_trace::DimName::*;
use tessera_trace::{Act, Linear, Model, Norm, PathSeg, Tensor, Vector};

/// Routed LatentMoE block with quantile-biased unbiased sigmoid gating.
pub struct River1MoeOf<E: ExpertSet> {
    pub router: Linear,
    pub router_bias: Vector,
    pub w_latent_down: Linear,
    pub latent_norm: Norm,
    pub experts: E,
    pub w_latent_up: Linear,
}

pub type Moe = River1MoeOf<PlainExperts>;
pub type RotatedMoe = River1MoeOf<CodedExperts>;

/// Routed MoE interface over plain or coded experts.
pub trait Routed: Sized {
    fn declare(m: &Model, p: &mut Vec<PathSeg>) -> Self;
    fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor;
}

impl<E: ExpertSet> Routed for River1MoeOf<E> {
    fn declare(m: &Model, p: &mut Vec<PathSeg>) -> Self {
        Self {
            router: part(m, p, "router", &[Hidden.into(), Experts.into()]),
            router_bias: part(m, p, "router_bias", &[Experts.into()]),
            w_latent_down: part(m, p, "w_latent_down", &[Hidden.into(), LATENT_DIM.into()]),
            latent_norm: part(m, p, "latent_norm", &[LATENT_DIM.into()]),
            experts: E::declare(m, p, &[LATENT_DIM.into()]),
            w_latent_up: part(m, p, "w_latent_up", &[LATENT_DIM.into(), Hidden.into()]),
        }
    }

    fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor {
        let logits = h.matmul(&self.router);
        let biased = logits.add_vector(&self.router_bias);
        let ids = biased.top_k(TopK);
        let raw = logits.take(&ids).act(Act::Sigmoid);
        let last = raw.ty().rank() as u32 - 1;
        let eps_pad = raw
            .slice(last, 0u64, 1u64)
            .scale(0.0)
            .shift(c.moe.combine_eps);
        let gates = raw
            .concat(&eps_pad)
            .unit_sum()
            .slice(last, 0u64, TopK)
            .scale(c.moe.combine_sum);
        let latent = h
            .matmul(&self.w_latent_down)
            .rms_norm(&self.latent_norm, c.layer_norm_eps);
        let combined = self.experts.apply(m, &latent, [&ids, &gates]);
        combined.matmul(&self.w_latent_up)
    }
}

/// Feed-forward branch: either leading dense SwiGLU or LatentMoE.
pub enum FfnBranch<R: Routed> {
    Dense(Swiglu),
    Moe(R),
}

impl<R: Routed> FfnBranch<R> {
    pub(crate) fn declare(m: &Model, p: &mut Vec<PathSeg>, is_dense: bool) -> Self {
        if is_dense {
            Self::Dense(part(m, p, "dense", &[Hidden.into(), DENSE_FFN.into()]))
        } else {
            Self::Moe(R::declare(m, p))
        }
    }

    pub(crate) fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor {
        match self {
            Self::Dense(d) => d.eval(h),
            Self::Moe(moe) => moe.apply(m, c, h),
        }
    }
}

/// Declares `n` parallel shared SwiGLU experts.
pub(crate) fn declare_shared(m: &Model, p: &mut Vec<PathSeg>, n: usize) -> Vec<Swiglu> {
    let mut out = Vec::with_capacity(n);
    for j in 0..n {
        p.push(PathSeg::Field("shared".into()));
        p.push(PathSeg::Index(j as u32));
        out.push(tessera_trace::Weights::declare(
            m,
            p,
            &[Hidden.into(), SHARED_FFN.into()],
        ));
        p.truncate(p.len() - 2);
    }
    out
}
