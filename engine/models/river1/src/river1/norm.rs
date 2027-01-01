//! Rank-128 Gated RMSNorm slice `(d)`.

use super::GATED_RANK;
use tessera_models_core::shared::part;
use tessera_trace::DimName::Hidden;
use tessera_trace::{DimExpr, Linear, Model, Norm, PathSeg, Tensor};

/// Low-rank SiLU-sigmoid gate on normed activations.
pub struct NormGate {
    pub w_down: Linear,
    pub w_up: Linear,
}

impl NormGate {
    pub(crate) fn declare(m: &Model, p: &mut Vec<PathSeg>) -> Self {
        let (h, r): (DimExpr, DimExpr) = (Hidden.into(), GATED_RANK.into());
        Self {
            w_down: part(m, p, "w_down", &[h.clone(), r.clone()]),
            w_up: part(m, p, "w_up", &[r, h]),
        }
    }
}

/// Extension trait for rank-128 gated RMSNorm `(d)`.
pub trait NormOp {
    fn apply(&self, x: &Tensor, eps: f32) -> Tensor;
}

/// RMSNorm paired with an optional rank-128 low-rank gate.
pub struct GatedNorm {
    pub norm: Norm,
    pub gate: Option<NormGate>,
}

impl GatedNorm {
    pub(crate) fn declare(m: &Model, p: &mut Vec<PathSeg>, gated: bool) -> Self {
        let norm = part(m, p, "norm", &[Hidden.into()]);
        let gate = gated.then(|| {
            p.push(PathSeg::Field("gated_norm".into()));
            let g = NormGate::declare(m, p);
            p.pop();
            g
        });
        Self { norm, gate }
    }
}

impl NormOp for GatedNorm {
    /// Skeleton stub: implement `y * sigmoid(silu(y @ w_down) @ w_up)` in slice `(d)`.
    fn apply(&self, x: &Tensor, eps: f32) -> Tensor {
        x.rms_norm(&self.norm, eps)
    }
}
