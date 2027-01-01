use crate::shard;
use tessera_graph::{DimName::*, Placement::Replicated, Role::Logits, testing::push, *};
use tessera_testkit::graphs::push_input;

#[test]
fn sconv_xsa_splits() {
    let [r, h, n, d] = [Rows, Hidden, Heads, HeadDim].map(DimExpr::from);
    let (hd, c, b) = (Heads * HeadDim, DimExpr::Const, false);
    let f = |s: &[DimExpr]| TensorType::new(Shape(s.to_vec()), DType::F32);
    let db = [(Seqs, 2), (Context, 8), (Rows, 8)].map(|(k, v)| Dim::bounded(k, v));
    let df = [(Hidden, 16), (Heads, 4), (HeadDim, 4)].map(|(k, v)| Dim::fixed(k, v));
    let mut g = Graph::new(db.into_iter().chain(df).collect());
    let (mut ins, u) = (vec![], TensorType::new([Rows], DType::U32));
    let [x, sl, ss] = [f(&[r.clone(), h.clone()]), u, f(&[r.clone(), c(1)])]
        .map(|ty| push_input(&mut g, &mut ins, ty, Logits));
    let [wq, wk, wv, wo, sca] =
        [(&hd, &h), (&hd, &h), (&hd, &h), (&h, &hd), (&h, &c(4))].map(|(a, b)| {
            let i = g.weights.len() as u32;
            g.weights.push(Weight {
                path: vec![],
                ty: f(&[a.clone(), b.clone()]),
            });
            push(&mut g, Op::Weight(i), &[])
        });
    let kv = f(&[Seqs.into(), Context.into(), n.clone(), d.clone()]);
    g.kept = vec![kv.clone(), kv, f(&[Seqs.into(), c(3), h.clone()])];
    let g = std::cell::RefCell::new(g);
    let p = |op, a: &[NodeId]| push(&mut g.borrow_mut(), op, a);
    let rs = |s: Vec<DimExpr>| Op::View(View::Reshape(Shape(s)));
    let ex = |axis, to| Op::View(View::Expand { axis, to });
    let rw = |s| Op::Row(Row(vec![s]));
    let h3 = [r.clone(), n.clone(), d.clone()];
    let [q, k, v] = [wq, wk, wv].map(|w| p(rs(h3.to_vec()), &[p(Op::Matmul, &[x, w])]));
    let sc = p(ex(1, n), &[p(rs(vec![r.clone(), c(1), c(1)]), &[ss])]);
    let q = p(rw(Stage::Mul), &[q, p(ex(2, d), &[sc])]);
    let [ka, va] = [(0, k), (1, v)].map(|(i, a)| p(Op::Append(i), &[a, sl, sl]));
    let att = Attend {
        mask: Mask::Causal,
        scale: 0.5,
        ragged: true,
        picked: b,
        sinks: b,
        rel_bias: b,
        slot_bias: b,
        tree: b,
    };
    let y = p(Op::Attend(att), &[q, ka, va, sl, sl]);
    let xsa = p(rw(Stage::Add), &[y, p(rw(Stage::Rms { eps: 1e-6 }), &[v])]);
    let cv = Conv {
        dilation: 1,
        state: Some(2),
        tree: b,
    };
    let o = p(Op::Matmul, &[p(rs(vec![r, hd]), &[xsa]), wo]);
    let node = p(rw(Stage::Add), &[x, p(Op::Conv(cv), &[o, sca, sl, sl])]);
    g.borrow_mut().entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ins,
        outputs: vec![Output { role: Logits, node }],
    });
    verify(&g.borrow()).unwrap();
    let sh = shard(&g.borrow(), &Parts::even(4)).unwrap();
    let [p0, p1, p2] = [0, 1, 2].map(Placement::split);
    let wp: Vec<_> = sh.graph.weights.iter().map(|w| w.ty.placement).collect();
    let kp: Vec<_> = sh.graph.kept.iter().map(|k| k.placement).collect();
    assert_eq!((sh.whole.len(), wp), (0, vec![p0, p0, p0, p1, Replicated]));
    assert_eq!(kp, [p2, p2, Replicated]);
}
