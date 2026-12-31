//! Simulator parity for Conv1D, DeltaNet and SSM on AX8860P.

use ax_tinyc::asm::{parse, write_axmodel};
use tessera_ax8860_axk::testutil::{Parity, bf16_pins, device};
use tessera_ax8860_delta as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::{Context, Hidden, Rows, Seqs};
use tessera_graph::{Act, DType::F32, Dim, DimExpr, DimName, Graph, PathSeg, TensorType};
use tessera_interp::Tensor;
use tessera_lower::{Pins, Source, lower};
use tessera_rules as _;
use tessera_testkit::graphs::{floats, ids};
use tessera_trace::{EntryKind, Model, Norm, Role, Taps, Tensor as Tr, Weights};

fn model(b: (DimName, u64), fixed: &[(DimName, u64)]) -> Model {
    let mut ds = vec![Dim::bounded(b.0, b.1)];
    ds.extend(fixed.iter().map(|&(d, n)| Dim::fixed(d, n)));
    Model::new(ds)
}

fn run_seq(g: &Graph, [seqs, at]: [usize; 2], bs: &[u64], need: &[&str], pins: Pins, tol: f64) {
    let dev = device(pins.clone());
    let (mut p, mut next) = (Parity::new(g, pins), vec![0u32; seqs]);
    for &rows in bs {
        let mut ins = p.inputs(&[(Rows, rows)]);
        let (mut slv, mut psv) = (Vec::new(), Vec::new());
        for i in 0..rows as usize {
            let s = i % seqs;
            slv.push(s as u32);
            psv.push(next[s]);
            next[s] += 1;
        }
        ins[at] = Tensor::u32(vec![rows as usize], slv);
        ins[at + 1] = Tensor::u32(vec![rows as usize], psv);
        let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
        let used: Vec<_> = plan.steps.iter().map(|s| s.rule).collect();
        assert!(need.iter().all(|r| used.contains(r)), "{used:?}");
        assert!(p.step(&[(Rows, rows)], &ins, &used) < tol);
    }
}

#[test]
fn delta_parity() {
    let [t, h, kh, vh, kd, vd] = ["T", "H", "KH", "VH", "KD", "VD"].map(DimName::named);
    let ds = [(Seqs, 2), (Hidden, 32), (kh, 2), (vh, 4)];
    let ds2 = [(kd, 16), (vd, 16), (t, 4), (h, 3)];
    let m = model((Rows, 16), &[ds, ds2].concat());
    let ep = [floats([Rows, Hidden]), ids([Rows]), ids([Rows])];
    let [x, sl, pos] = m.entry(EntryKind::Step, ep);
    let lin = |n: &str, u: &Tr, a: DimExpr, b: DimExpr| {
        let ty = TensorType::new(vec![a, b], F32);
        u.matmul_rows(&m.weight(&[PathSeg::Field(n.into())], ty))
    };
    let filt = |wn, cn: &str, hh: DimName, dd: DimName| {
        let mut p = vec![PathSeg::Field(cn.into())];
        let tp = Taps::declare(&m, &mut p, &[hh * dd, t.into()]);
        let st = m.kept(TensorType::new(vec![Seqs.into(), h.into(), hh * dd], F32));
        let y = lin(wn, &x, hh * dd, Hidden.into()).conv_rows(&tp, 1, &st, [&sl, &pos]);
        y.act(Act::Silu).reshape([Rows, hh, dd])
    };
    let q = filt("wq", "cq", kh, kd).rms(1e-6);
    let k = filt("wk", "ck", kh, kd).rms(1e-6).scale(0.25);
    let v = filt("wv", "cv", vh, vd);
    let z = lin("wz", &x, vh * vd, Hidden.into()).reshape([Rows, vh, vd]);
    let a = lin("wa", &x, vh.into(), Hidden.into()).act(Act::Softplus);
    let b = lin("wb", &x, vh.into(), Hidden.into()).act(Act::Sigmoid);
    let dst = m.kept(TensorType::new([Seqs, vh, kd, vd], F32));
    let mut np = vec![PathSeg::Field("dn".into())];
    let dn = Norm::declare(&m, &mut np, &[vd.into()]);
    let dy = m.delta_rows(0.25, &dst, [&q, &k, &v], [&a.scale(-0.5), &b], [&sl, &pos]);
    let dy = dy.rms_norm(&dn, 1e-6).mul(&z.act(Act::Silu));
    let dy = dy.reshape(vec![Rows.into(), vh * vd]);
    let out = x.add(&lin("wo", &dy, Hidden.into(), vh * vd));
    let g = m.finish([(Role::Logits, &out)]);
    let need = ["ax8860_conv", "ax8860_delta", "ax8860_gemm"];
    for (pins, tol) in [(Pins::default(), 1e-4), (bf16_pins(), 0.06)] {
        run_seq(&g, [2, 1], &[4, 2, 1], &need, pins, tol);
    }
}

#[test]
fn ssm_parity() {
    let [hh, gg, ns, hd] = ["H", "G", "N", "P"].map(DimName::named);
    let step_g = |s, h, g, n, p| {
        let m = model((Rows, 16), &[(Seqs, s), (hh, h), (gg, g), (ns, n), (hd, p)]);
        let st = m.kept(TensorType::new([Seqs, hh, ns, hd], F32));
        let (x, bc) = (floats([Rows, hh, hd]), floats([Rows, gg, ns]));
        let (sc, id) = (floats([Rows, hh]), ids([Rows]));
        let ep = [x, bc.clone(), bc, sc.clone(), sc, id.clone(), id];
        let [x, b, c, dec, dt, sl, pos] = m.entry(EntryKind::Step, ep);
        let y = m.ssm_rows(&st, [&x, &b, &c], [&dec, &dt], [&sl, &pos]);
        m.finish([(Role::Logits, &y)])
    };
    let g = step_g(2, 4, 2, 8, 16);
    for (pins, tol) in [(Pins::default(), 1e-4), (bf16_pins(), 1e-2)] {
        run_seq(&g, [2, 5], &[4, 2, 1], &["ax8860_ssm"], pins, tol);
    }
    let dev = device(bf16_pins());
    let check = |gr: &Graph, sizes: &[(DimName, u64)]| {
        let plan = lower(gr, 0, sizes, &dev).unwrap();
        let step = plan.steps.iter().find(|s| s.rule == "ax8860_ssm").unwrap();
        let Source::Fixed { text, .. } = step.kernel.source() else {
            panic!()
        };
        let axm = write_axmodel(&parse(text[Backend::Ax8860]).unwrap()).unwrap();
        assert!(!axm.is_empty());
    };
    check(&step_g(16, 32, 1, 16, 64), &[(Rows, 16)]);
    let ds = [(Seqs, 1), (hh, 32), (gg, 1), (ns, 16), (hd, 64)];
    let mf = model((Context, 128), &ds);
    let fx = floats([Seqs, Context, hh, hd]);
    let fbc = floats([Seqs, Context, gg, ns]);
    let fsc = floats([Seqs, Context, hh]);
    let [fx, fb, fc, fdec, fdt] =
        mf.entry(EntryKind::Forward, [fx, fbc.clone(), fbc, fsc.clone(), fsc]);
    let gf = mf.finish([(Role::Logits, &mf.ssm([&fx, &fb, &fc], [&fdec, &fdt]))]);
    check(&gf, &[(Context, 128)]);
}

#[test]
fn fast_conv_delta_parity() {
    let [t, h, kh, vh, d] = ["T", "H", "KH", "VH", "D"].map(DimName::named);
    for (seqs, batches) in [(1u64, &[32u64, 16, 1][..]), (4, &[4, 4])] {
        let ds = [(Seqs, seqs), (kh, 2), (vh, 4), (d, 128), (t, 4), (h, 3)];
        let m = model((Rows, 32), &ds);
        let st = m.kept(TensorType::new([Seqs, vh, d, d], F32));
        let cst = m.kept(TensorType::new(vec![Seqs.into(), h.into(), kh * d], F32));
        let mut cp = vec![PathSeg::Field("cw".into())];
        let tp = Taps::declare(&m, &mut cp, &[kh * d, t.into()]);
        let (qk, v) = (floats([Rows, kh, d]), floats([Rows, vh, d]));
        let (sc, id) = (floats([Rows, vh]), ids([Rows]));
        let ep = [qk.clone(), qk, v, sc.clone(), sc, id.clone(), id];
        let [qx, k, v, a, b, sl, pos] = m.entry(EntryKind::Step, ep);
        let q = qx
            .reshape(vec![Rows.into(), kh * d])
            .conv_rows(&tp, 1, &cst, [&sl, &pos]);
        let q = q.reshape([Rows, kh, d]).rms(1e-6);
        let k = k.rms(1e-6).scale(0.088_388_35);
        let (a, b) = (a.act(Act::Softplus).scale(-0.5), b.act(Act::Sigmoid));
        let dy = m.delta_rows(0.088_388_35, &st, [&q, &k, &v], [&a, &b], [&sl, &pos]);
        let g = m.finish([(Role::Logits, &dy)]);
        let need = ["ax8860_conv", "ax8860_delta"];
        run_seq(&g, [seqs as usize, 5], batches, &need, bf16_pins(), 0.015);
    }
}
