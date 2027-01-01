use crate::shard;
use tessera_graph::{Composite::*, DimName::*, Placement::*, Role::*, testing::push, *};
use tessera_testkit::graphs::{floats, ids};

#[test]
fn sconv_xsa_splits() {
    for m in 0..4u8 {
        let [r, h, n, d] = [Rows, Hidden, Heads, HeadDim].map(DimExpr::from);
        let (hd, c, b) = (Heads * HeadDim, DimExpr::Const, false);
        let sh = |s: &[&DimExpr]| Shape(s.iter().map(|&x| x.clone()).collect());
        let f = |s: &[&DimExpr]| TensorType::new(sh(s), DType::F32);
        let db = [(Seqs, 2), (Context, 8), (Rows, 8)].map(|(k, v)| Dim::bounded(k, v));
        let df = [(Hidden, 16), (Heads, 4), (HeadDim, 4)].map(|(k, v)| Dim::fixed(k, v));
        let mut g = Graph::new(db.into_iter().chain(df).collect());
        let (t, s) = ([&hd, &h], [&h, &hd]);
        let mw = |ty| Weight { path: vec![], ty };
        g.weights = [t, t, t, s, [&h, &c(4)], s].map(|a| mw(f(&a))).into();
        let kv = f(&[&Seqs.into(), &Context.into(), &n, &d]);
        g.kept = vec![kv.clone(), kv, f(&[&Seqs.into(), &c(3), &h])];
        let g = std::cell::RefCell::new(g);
        let p = |op, a: &[NodeId]| push(&mut g.borrow_mut(), op, a);
        let [wq, wk, wv, wo, sca, w5] = [0, 1, 2, 3, 4, 5].map(|i| p(Op::Weight(i), &[]));
        let rs = |s: &[&DimExpr]| Op::View(View::Reshape(sh(s)));
        let ex = |axis, to| Op::View(View::Expand { axis, to });
        let rw = |s| Op::Row(Row(vec![s]));
        let mk = |node| Output { role: Logits, node };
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
        let cv = Conv {
            dilation: 1,
            state: Some(2),
            tree: b,
        };
        for entry in 0..(1 + u32::from(m == 1)) {
            g.borrow_mut().entries.push(Entry {
                kind: EntryKind::Step,
                inputs: vec![floats([Rows, Hidden]), ids([Rows]), floats([Rows])],
                outputs: vec![],
            });
            let [x, sl, ss] = [0, 1, 2].map(|port| p(Op::Input { entry, port }, &[]));
            let [q, k, v] = [wq, wk, wv].map(|w| p(rs(&[&r, &n, &d]), &[p(Op::Matmul, &[x, w])]));
            let s0 = p(rs(&[&r, &c(1), &c(1)]), &[ss]);
            let s2 = p(ex(2, d.clone()), &[p(ex(1, n.clone()), &[s0])]);
            let q = p(rw(Stage::Mul), &[q, s2]);
            let rg = (m == 3).then(|| Region::new(Layer, [s0, q], vec![ss], vec![s2]));
            g.borrow_mut().regions.extend(rg);
            let [ka, va] = [(0, k), (1, v)].map(|(i, a)| p(Op::Append(i), &[a, sl, sl]));
            let y = p(Op::Attend(att.clone()), &[q, ka, va, sl, sl]);
            let xs = p(rw(Stage::Add), &[y, p(rw(Stage::Rms { eps: 1e-6 }), &[v])]);
            let fl = p(rs(&[&r, &hd]), &[xs]);
            let oc = p(Op::Conv(cv), &[p(Op::Matmul, &[fl, wo]), sca, sl, sl]);
            let node = p(rw(Stage::Add), &[x, oc]);
            g.borrow_mut().entries[entry as usize].outputs = match m {
                1 => vec![mk(p(rw(Stage::Add), &[node, p(Op::Matmul, &[fl, w5])]))],
                2 => vec![mk(node), mk(p(Op::Matmul, &[fl, w5]))],
                _ => vec![mk(node)],
            };
        }
        let ([p0, p1, p2], rp) = ([0, 1, 2].map(Placement::split), Replicated);
        let s = shard(&g.into_inner(), &Parts::even(4)).unwrap();
        let w: Vec<_> = s.graph.weights.iter().map(|w| w.ty.placement).collect();
        let k: Vec<_> = s.graph.kept.iter().map(|k| k.placement).collect();
        let ok = s.whole.is_empty();
        assert!(m != 0 || (ok && w == [p0, p0, p0, p1, rp, rp] && k == [p2, p2, rp]));
        assert!((m != 1 || (ok && w[5] == p1)) && (m != 2 || w[5] != p1));
    }
}
