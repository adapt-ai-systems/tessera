//! Engram conditional memory slice `(f)`.

use super::{Config, ENGRAM_DIM, HC};
use tessera_models_core::shared::{cat, part};
use tessera_trace::DimName::Hidden;
use tessera_trace::{Act, DType, DimExpr, Linear, Model, PathSeg, Shape, Tensor, TensorType};

/// Extension trait for Engram smooth-gated stream injection `(f)`.
pub trait EngramOp {
    fn apply(&self, c: &Config, x: &Tensor, raw: &Tensor, lead: &[DimExpr]) -> Tensor;
}

/// Per-layer Engram projection and per-stream gate gains.
pub struct River1Engram {
    pub wkv: Linear,
    pub q: Tensor,
    pub k: Tensor,
}

impl River1Engram {
    pub(crate) fn declare(m: &Model, p: &mut Vec<PathSeg>, c: &Config) -> Self {
        let hid: DimExpr = Hidden.into();
        let in_dim: DimExpr = ENGRAM_DIM.into();
        let kv_out = DimExpr::Const(c.mhc.streams + 1) * hid;
        let gain = |m: &Model, p: &mut Vec<PathSeg>, name: &str| {
            p.push(PathSeg::Field(name.into()));
            let t = m.weight(
                p,
                TensorType::new(Shape(vec![HC.into(), Hidden.into()]), DType::F32),
            );
            p.pop();
            t
        };
        Self {
            wkv: part(m, p, "wkv", &[in_dim, kv_out]),
            q: gain(m, p, "q"),
            k: gain(m, p, "k"),
        }
    }
}

impl EngramOp for River1Engram {
    /// Skeleton stub: replace `SignedSqrt` with `engram_gate_smooth` in slice `(f)`.
    fn apply(&self, c: &Config, x: &Tensor, raw: &Tensor, lead: &[DimExpr]) -> Tensor {
        let axis = lead.len() as u32;
        let hc_hid = cat(lead, [HC.into(), Hidden.into()]);
        let kv = raw.matmul(&self.wkv);
        let key = kv.slice(axis, 0u64, HC * Hidden).reshape(hc_hid);
        let val = kv
            .slice(axis, c.mhc.streams * c.stack.hidden, Hidden)
            .reshape(cat(lead, [1u64.into(), Hidden.into()]))
            .expand(axis, HC);
        let qn = x.rms(c.attn.qk_norm_eps).mul(&self.q);
        let kn = key.rms(c.attn.qk_norm_eps).mul(&self.k);
        let scale = (c.stack.hidden as f32).sqrt();
        let gate_hc = qn
            .mul(&kn)
            .mean(axis + 1)
            .scale(scale)
            .act(Act::SignedSqrt)
            .act(Act::Sigmoid);
        let gate = gate_hc
            .reshape(cat(lead, [HC.into(), 1u64.into()]))
            .expand(axis + 1, Hidden);
        x.add(&val.mul(&gate))
    }
}
