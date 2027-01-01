//! Partial adjacent-pair RoPE slice `(e)`.

use tessera_trace::{DimExpr, Tensor};

/// Extension trait for partial adjacent-pair rotary embeddings `(e)`.
pub trait RopeOp {
    fn apply(
        &self,
        x: &Tensor,
        positions: &Tensor,
        rotary_dim: u64,
        theta: f32,
        lead: &[DimExpr],
    ) -> Tensor;
}

/// Partial adjacent-pair RoPE hook (`rotary_dim = 64`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PartialRope;

impl RopeOp for PartialRope {
    /// Skeleton stub: slice `0..rotary_dim` with `Pairs::Adjacent` in slice `(e)`.
    fn apply(
        &self,
        x: &Tensor,
        _positions: &Tensor,
        _rotary_dim: u64,
        _theta: f32,
        _lead: &[DimExpr],
    ) -> Tensor {
        x.clone()
    }
}
