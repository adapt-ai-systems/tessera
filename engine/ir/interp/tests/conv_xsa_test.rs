//! Head-TP sharding and parity for conv-XSA attention.

use tessera_graph::{DimName::*, Placement::*, Role::*, *};
use tessera_graph_passes::shard;
use tessera_interp::{Tensor, run, run_parts};
use tessera_testkit::{
    Noise,
    graphs::{floats, ids},
    max_abs_diff, weights,
};
use tessera_trace::{Linear, Model, Taps, Weights};

#[test]
fn conv_xsa_parity() {
    let db = [(Seqs, 2), (Context, 8), (Rows, 8)].map(|(d, n)| Dim::bounded(d, n));
    let df = [(Hidden, 16), (Heads, 4), (HeadDim, 4)].map(|(d, n)| Dim::fixed(d, n));
    let m = Model::new(db.into_iter().chain(df).collect());
    let (hd, h, c, mut p) = (
        Heads * HeadDim,
        DimExpr::from(Hidden),
        DimExpr::Const,
        vec![],
    );
    let [wq, wk, wv] = [0; 3].map(|_| Linear::declare(&m, &mut p, &[h.clone(), hd.clone()]));
    let [wc, wo] =
        [&[h.clone(), h.clone()], &[hd.clone(), h.clone()]].map(|s| Linear::declare(&m, &mut p, s));
    let sca = Taps::declare(&m, &mut p, &[h.clone(), c(4)]);
    let kv_ty = TensorType::new([Seqs, Context, Heads, HeadDim], DType::F32);
    let [kc, vc] = [0; 2].map(|_| m.kept(kv_ty.clone()));
    let cs = m.kept(TensorType::new(
        Shape(vec![Seqs.into(), c(3), h]),
        DType::F32,
    ));
    let (f, i) = (floats([Rows, Hidden]), ids([Rows]));
    let [x, sl, pos, ss] = m.entry(EntryKind::Step, [f, i.clone(), i, floats([Rows])]);
    let q = x.matmul(&wq).reshape([Rows, Heads, HeadDim]);
    let lat = x.matmul(&wc);
    let [k, v] = [&wk, &wv].map(|w| lat.matmul(w).reshape([Rows, Heads, HeadDim]));
    let sc = ss
        .reshape(Shape(vec![Rows.into(), c(1)]))
        .expand(1, HeadDim);
    let q = q.permute(&[1, 0, 2]).mul(&sc).permute(&[1, 0, 2]);
    let [ka, va] = [k.append(&kc, [&sl, &pos]), v.append(&vc, [&sl, &pos])];
    let y = m.attend_rows(Mask::Causal, 0.5, [&q, &ka, &va], [&sl, &pos], None);
    let fl = y.add(&v.rms(1e-6)).reshape(Shape(vec![Rows.into(), hd]));
    let out = x.add(&fl.matmul(&wo).conv_rows(&sca, 1, &cs, [&sl, &pos]));
    let g = m.finish([(Logits, &out)]);
    let ([p0, p1, p2], rp) = ([0, 1, 2].map(Placement::split), Replicated);
    let ws = weights(&g, &mut Noise(73));
    let mut rng = Noise(901);
    let ins = [
        rng.tensor(vec![4, 16]),
        Tensor::u32(vec![4], vec![0; 4]),
        Tensor::u32(vec![4], vec![0, 1, 2, 3]),
        rng.tensor(vec![4]),
    ];
    let want = run(&g, &ws, 0, &ins).unwrap();
    for ranks in [2, 4] {
        let parts = Parts::even(ranks);
        let sh = shard(&g, &parts).unwrap();
        let w: Vec<_> = sh.graph.weights.iter().map(|w| w.ty.placement).collect();
        let k: Vec<_> = sh.graph.kept.iter().map(|k| k.placement).collect();
        assert!(sh.whole.is_empty() && w == [p0, p0, p0, rp, p1, rp] && k == [p2, p2, rp]);
        let got = run_parts(&sh.graph, &ws, 0, &ins, &parts).unwrap();
        let d = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(d < 1e-4, "tp={ranks} diff={d}");
    }
}
