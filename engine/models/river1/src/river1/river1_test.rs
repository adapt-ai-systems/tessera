use super::attn::{ShortConv, apply_xsa};
use super::{CONV_HIST, CONV_K, Config, LOCAL_KV, Moe, RotatedMoe, program, ssmax_table, stepper};
use tessera_graph::{Parts, PathSeg, Placement, verify};
use tessera_graph_passes::shard;
use tessera_interp::{Store, Tensor, run, run_kept, run_parts};
use tessera_models_core::shared::{port, rows};
use tessera_testkit::{Noise, max_abs_diff, weights};
use tessera_trace::DimName::*;
use tessera_trace::{Act, DType, Dim, EntryKind, Graph, Model, Role, Size, TensorType};

fn run_f32(g: &Graph, ws: &[Tensor], ins: &[Tensor]) -> Vec<f32> {
    run(g, ws, 0, ins).unwrap()[0].floats().unwrap().to_vec()
}

fn fill_weights(g: &Graph, c: &Config, off_ssmax: bool) -> Vec<Tensor> {
    let mut ws = weights(g, &mut Noise(461));
    let ss = if off_ssmax {
        vec![1.0f32; c.stack.max_context as usize]
    } else {
        ssmax_table(c.stack.max_context as usize, c.attn.global_ssmax_clipped)
    };
    for (w, t) in g.weights.iter().zip(&mut ws) {
        let nm = PathSeg::dotted(&w.path);
        if nm == "ssmax" {
            *t = Tensor::f32(t.shape.clone(), ss.clone());
        } else if nm.ends_with(".mhc.scale") {
            *t = Tensor::f32(t.shape.clone(), vec![0.1f32; t.len()]);
        }
    }
    ws
}

fn conv_graph(ch: u64, ctx: u64, step: bool) -> Graph {
    let mut dims = vec![
        Dim::bounded(Seqs, 1),
        Dim::bounded(Context, ctx),
        Dim::fixed(Hidden, ch),
        Dim::fixed(CONV_K, 4),
        Dim::fixed(CONV_HIST, 3),
    ];
    if step {
        dims.push(Dim {
            name: Rows,
            size: Size::Bounded(ctx),
        });
    }
    let m = Model::new(dims);
    let sc = ShortConv::declare(&m, &mut vec![], Hidden.into());
    let y = if step {
        let ps = [
            port(Role::Logits, [Rows, Hidden], DType::F32),
            port(Role::Positions, [Rows], DType::U32),
            port(Role::Slots, [Rows], DType::U32),
        ];
        let i = m.entry_many(EntryKind::Step, &ps);
        let st = m.kept(TensorType::new([Seqs, CONV_HIST, Hidden], DType::F32));
        sc.apply(&i[0], Some((&st, [&i[2], &i[1]])))
    } else {
        let ps = [port(Role::Logits, [Seqs, Context, Hidden], DType::F32)];
        sc.apply(&m.entry_many(EntryKind::Forward, &ps)[0], None)
    };
    m.finish([(Role::Logits, &y)])
}

#[test]
fn step_parity() {
    let (mut c, parts) = (Config::small(), Parts::even(4));
    c.attn.global_ssmax_clipped = false;
    let (fwd, stp) = (program::<Moe>(&c), stepper::<Moe>(&c));
    verify(&fwd).unwrap();
    verify(&stp).unwrap();
    verify(&stepper::<RotatedMoe>(&c)).unwrap();

    // TP=4 shards MLP, shared, and output_proj (attn stays replicated).
    let mut c4 = Config::small();
    (c4.stack.hidden, c4.stack.heads) = (128, 8);
    (c4.attn.local_kv_heads, c4.attn.mla_kv_heads) = (4, 4);
    let (f4, s4) = (program::<Moe>(&c4), stepper::<Moe>(&c4));
    let (sh_f, sh_s) = (shard(&f4, &parts).unwrap(), shard(&s4, &parts).unwrap());
    verify(&sh_f.graph).unwrap();
    verify(&sh_s.graph).unwrap();
    let split: Vec<_> = sh_s
        .graph
        .weights
        .iter()
        .filter(|w| !matches!(w.ty.placement, Placement::Replicated))
        .collect();
    assert!(
        split.len() > 20
            && split.iter().all(|w| {
                let n = PathSeg::dotted(&w.path);
                n == "output_proj" || n.contains(".mlp.") || n.contains(".shared.")
            })
    );
    verify(
        &shard(&stepper::<Moe>(&Config::river1_base(4, 4096)), &parts)
            .unwrap()
            .graph,
    )
    .unwrap();

    let (ws, ws_off, ws4, vocab) = (
        fill_weights(&fwd, &c, false),
        fill_weights(&fwd, &c, true),
        fill_weights(&f4, &c4, false),
        c.stack.vocab as usize,
    );
    let toks = vec![3u32, 11, 27, 5, 42, 19, 8];
    let in_f = [
        Tensor::u32(vec![1, 7], toks.clone()),
        Tensor::u32(vec![1, 7], (0..7).collect()),
    ];
    let want = run_f32(&fwd, &ws, &in_f);
    assert!(max_abs_diff(&want, &run_f32(&fwd, &ws_off, &in_f)) > 0.0);
    let w4 = run_f32(&f4, &ws4, &in_f);
    let g4 = run_parts(&sh_f.graph, &ws4, 0, &in_f, &parts).unwrap();
    let in_s4 = [
        Tensor::u32(vec![7], toks.clone()),
        Tensor::u32(vec![7], (0..7).collect()),
        Tensor::u32(vec![7], vec![0; 7]),
    ];
    let gs4 = run_parts(&sh_s.graph, &ws4, 0, &in_s4, &parts).unwrap();
    assert!(max_abs_diff(g4[0].floats().unwrap(), &w4) < 1e-4);
    assert!(max_abs_diff(gs4[1].floats().unwrap(), &w4) < 1e-4);

    let (mut st, mut cur) = (Store::default(), 0usize);
    for n in [4usize, 1, 1, 1] {
        let p = (cur as u32..(cur + n) as u32).collect();
        let ins = [
            Tensor::u32(vec![n], toks[cur..cur + n].to_vec()),
            Tensor::u32(vec![n], p),
            Tensor::u32(vec![n], vec![0; n]),
        ];
        let got = run_kept(&stp, &ws, &mut st, 0, &ins).unwrap();
        let slice = &want[cur * vocab..(cur + n) * vocab];
        assert!(max_abs_diff(got[1].floats().unwrap(), slice) < 1e-4);
        cur += n;
    }
}

#[test]
fn attn_invariants() {
    // Clipped SSMax boundaries and active ON vs OFF divergence.
    let cl = ssmax_table(1_048_576, true);
    assert!(cl[0] == 1.0 && cl[4095] == 1.0 && cl[4096] > 1.0);
    assert!((cl[1_048_575] - 171.0f32.powf(0.1)).abs() < 1e-6);
    let mut hi_cfg = Config::small();
    hi_cfg.stack.max_context = 1_048_576;
    let f_hi = program::<Moe>(&hi_cfg);
    let hi_p = vec![0, 4095, 4096, 8192, 65_536, 262_144, 1_048_575];
    let in_hi = [
        Tensor::u32(vec![1, 7], vec![3, 11, 27, 5, 42, 19, 8]),
        Tensor::u32(vec![1, 7], hi_p),
    ];
    let y_on = run_f32(&f_hi, &fill_weights(&f_hi, &hi_cfg, false), &in_hi);
    let y_off = run_f32(&f_hi, &fill_weights(&f_hi, &hi_cfg, true), &in_hi);
    assert!(max_abs_diff(&y_on, &y_off) > 1e-3);

    // Reject non-MLA global layers with mismatched KV head counts.
    let mut bad_kv = Config::small();
    bad_kv.attn.global_mla_projected = false;
    bad_kv.attn.global_kv_heads = 1;
    assert!(std::panic::catch_unwind(|| program::<Moe>(&bad_kv)).is_err());

    // Causal 4-tap short conv chunked parity and doc reset.
    let (cf, cs) = (conv_graph(4, 16, false), conv_graph(4, 16, true));
    let w = vec![Tensor::f32(
        vec![4, 4],
        (1..=16).map(|i| i as f32 * 0.1).collect(),
    )];
    let x: Vec<f32> = (0..40).map(|i| (i as f32 * 0.23).sin()).collect();
    let want = run_f32(&cf, &w, &[Tensor::f32(vec![1, 10, 4], x.clone())]);
    let (mut st, mut cur) = (Store::default(), 0usize);
    for (n, pos) in [(4usize, 0u32), (3, 4), (1, 7), (1, 8), (1, 9), (1, 0)] {
        let base = if pos == 0 && cur > 0 { 0 } else { cur };
        let ins = [
            Tensor::f32(vec![n, 4], x[base * 4..(base + n) * 4].to_vec()),
            Tensor::u32(vec![n], (pos..pos + n as u32).collect()),
            Tensor::u32(vec![n], vec![0; n]),
        ];
        let got = run_kept(&cs, &w, &mut st, 0, &ins).unwrap();
        assert!(max_abs_diff(got[0].floats().unwrap(), &want[base * 4..(base + n) * 4]) < 1e-6);
        cur += n;
    }

    // XSA: zero-V keeps y, parallel cancels, gate=0 scales by 1.
    let m = Model::new(vec![
        Dim::bounded(Seqs, 1),
        Dim::bounded(Context, 2),
        Dim::fixed(Heads, 4),
        Dim::fixed(LOCAL_KV, 2),
        Dim::fixed(HeadDim, 16),
    ]);
    let ps = [
        port(Role::Logits, [Seqs, Context, Heads, HeadDim], DType::F32),
        port(Role::Ple, [Seqs, Context, LOCAL_KV, HeadDim], DType::F32),
        port(Role::Positions, [Seqs, Context, Heads], DType::F32),
    ];
    let i = m.entry_many(EntryKind::Forward, &ps);
    let xsa = apply_xsa(
        &i[0],
        &i[1],
        &rows([]),
        [LOCAL_KV.into(), Heads.into(), HeadDim.into()],
        (2, 16, 1e-6),
    );
    let g = i[2]
        .act(Act::Sigmoid)
        .scale(2.0)
        .reshape(rows([Heads.into(), 1u64.into()]))
        .expand(3, HeadDim);
    let xg = m.finish([(Role::Logits, &xsa), (Role::Ple, &xsa.mul(&g))]);
    let (mut y, mut v) = (vec![0.5f32; 128], vec![0.0f32; 64]);
    v[32..].fill(0.4);
    y[64..].fill(0.8);
    let ins = [
        Tensor::f32(vec![1, 2, 4, 16], y.clone()),
        Tensor::f32(vec![1, 2, 2, 16], v),
        Tensor::f32(vec![1, 2, 4], vec![0.0; 8]),
    ];
    let outs = run(&xg, &[], 0, &ins).unwrap();
    let (o0, o1) = (outs[0].floats().unwrap(), outs[1].floats().unwrap());
    assert!(max_abs_diff(&o0[..64], &y[..64]) < 1e-6);
    assert!(max_abs_diff(&o0[64..], &[0.0; 64]) < 1e-5 && max_abs_diff(o0, o1) < 1e-6);
}
