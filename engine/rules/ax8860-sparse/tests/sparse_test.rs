//! Simulator parity for AX8860P MLA, sparse attention and reduction rules.

use ax_tinyc::asm::{parse, write_axmodel};
use tessera_ax8860_axk::testutil::{Parity, bf16_pins, device};
use tessera_ax8860_sparse as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::{Context, Experts, HeadDim, Heads, Hidden, KvHeads, Rows, Seqs, TopK};
use tessera_graph::{
    Act, DType, Dim, DimExpr, DimName, DualAttend, GroupIndex, Mask, Pairs, PathSeg, PoolKv, Qsa,
    SparseIndex, TensorType,
};
use tessera_interp::Tensor;
use tessera_lower::{Pins, Source, lower};
use tessera_rules as _;
use tessera_testkit::graphs::{floats, ids};
use tessera_trace::{EntryKind, Model, Norm, Role, Weights};

const K_DIM: DimName = DimName::named("KDim");
const V_DIM: DimName = DimName::named("VDim");
const SUB_DIM: DimName = DimName::named("SubDim");
const POOL_ST: DimName = DimName::named("PoolSt");
const RATIO: DimName = DimName::named("Ratio");
const RAW_W: DimName = DimName::named("RawW");
const STREAM: DimName = DimName::named("Stream");

fn step_ids(rows: usize, seqs: u32, next: &mut [u32]) -> [Tensor; 2] {
    let (mut sl, mut ps) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
    for i in 0..rows as u32 {
        let s = i % seqs;
        sl.push(s);
        ps.push(next[s as usize]);
        next[s as usize] += 1;
    }
    [Tensor::u32(vec![rows], sl), Tensor::u32(vec![rows], ps)]
}

#[test]
fn mla_attend_parity() {
    let dims = [
        Dim::bounded(Rows, 16),
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, 32),
        Dim::fixed(Heads, 4),
        Dim::fixed(KvHeads, 1),
        Dim::fixed(K_DIM, 576),
        Dim::fixed(V_DIM, 512),
    ];
    let m = Model::new(dims.to_vec());
    let kk = m.kept(TensorType::new([Seqs, Context, KvHeads, K_DIM], DType::F32));
    let vk = m.kept(TensorType::new([Seqs, Context, KvHeads, V_DIM], DType::F32));
    let [q, k, v, sk, sl, pos] = m.entry(
        EntryKind::Step,
        [
            floats([Rows, Heads, K_DIM]),
            floats([Rows, KvHeads, K_DIM]),
            floats([Rows, KvHeads, V_DIM]),
            floats([Heads]),
            ids([Rows]),
            ids([Rows]),
        ],
    );
    let ka = k.append(&kk, [&sl, &pos]);
    let va = v.append(&vk, [&sl, &pos]);
    let y = m.attend_rows_sinks(Mask::Back(8), 0.1, [&q, &ka, &va], [&sl, &pos], None, &sk);
    let g = m.finish([(Role::Logits, &y)]);
    let rules = ["ax8860_append_ring", "ax8860_append_ring", "ax8860_mla"];
    for pins in [Pins::default(), bf16_pins()] {
        let (mut p, mut next) = (Parity::new(&g, pins), [0u32; 2]);
        for rows in [6u64, 2] {
            let sizes = [(Rows, rows), (Context, 32)];
            let mut x = p.inputs(&sizes);
            [x[4], x[5]] = step_ids(rows as usize, 2, &mut next);
            assert!(p.step(&sizes, &x, &rules) < 0.005);
        }
    }
}

fn check_axmodel(g: &tessera_graph::Graph, sizes: &[(DimName, u64)], rule: &str) {
    let plan = lower(g, 0, sizes, &device(bf16_pins())).unwrap();
    let step = plan.steps.iter().find(|s| s.rule == rule).unwrap();
    let Source::Fixed { text, .. } = step.kernel.source() else {
        panic!("missing asm for {rule}");
    };
    assert!(
        !write_axmodel(&parse(text[Backend::Ax8860]).unwrap())
            .unwrap()
            .is_empty()
    );
}

fn make_group_index(
    [rows, seqs, ctx, heads, dim]: [u64; 5],
    [ratio, rope, g_tk, c_tk]: [u32; 4],
) -> tessera_graph::Graph {
    let ds = [
        Dim::bounded(Rows, rows),
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::fixed(Heads, heads),
        Dim::fixed(HeadDim, dim),
        Dim::fixed(SUB_DIM, dim / u64::from(ratio)),
        Dim::fixed(RATIO, u64::from(ratio)),
        Dim::fixed(RAW_W, dim * 2),
    ];
    let m = Model::new(ds.to_vec());
    let raw_st = m.kept(TensorType::new([Seqs, RATIO, RAW_W], DType::F32));
    let grp_k = m.kept(TensorType::new([Seqs, Context, SUB_DIM], DType::F32));
    let ep = [
        floats([Rows, Heads, HeadDim]),
        floats([Rows, Heads]),
        floats([Rows, HeadDim]),
        floats([Rows, HeadDim]),
        floats([RATIO, HeadDim]),
        floats([HeadDim]),
        ids([Rows]),
        ids([Rows]),
    ];
    let [q, hw, kv, kg, ape, kn, sl, pos] = m.entry(EntryKind::Step, ep);
    let op = GroupIndex {
        layer_norm: false,
        rope_leading: false,
        include_complete_cur: false,
        ratio,
        rope,
        theta: 10_000.0,
        eps: 1e-6,
        group_topk: g_tk,
        candidate_topk: c_tk,
        raw_state: None,
        group_cache: None,
        tree: false,
    };
    let out = m.group_index_rows(
        op,
        [&q, &hw, &kv, &kg, &ape, &kn],
        [&sl, &pos],
        [&raw_st, &grp_k],
    );
    m.finish([(Role::Tokens, &out)])
}

#[test]
fn group_reduce_parity() {
    let g = make_group_index([16, 2, 16, 4, 32], [2, 16, 2, 4]);
    let (mut p, mut next) = (Parity::new(&g, Pins::default()), [0u32; 2]);
    for rows in [6u64, 4] {
        let sizes = [(Rows, rows), (Context, 16)];
        let mut x = p.inputs(&sizes);
        [x[6], x[7]] = step_ids(rows as usize, 2, &mut next);
        p.step(&sizes, &x, &["ax8860_group_index"]);
    }
    let m2 = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(STREAM, 4),
        Dim::fixed(Hidden, 48),
    ]);
    let [x, w] = m2.entry(
        EntryKind::Forward,
        [floats([Rows, STREAM, Hidden]), floats([Rows, STREAM])],
    );
    let g2 = m2.finish([(Role::Logits, &x.mix(1, &w))]);
    let mut p2 = Parity::new(&g2, bf16_pins());
    let x2 = p2.inputs(&[(Rows, 6)]);
    assert!(p2.step(&[(Rows, 6)], &x2, &["ax8860_reduce"]) < 0.005);
    for (g_tk, c_tk) in [(16u32, 128u32), (64, 512)] {
        let gg = make_group_index([1, 1, 1024, 16, 64], [8, 32, g_tk, c_tk]);
        check_axmodel(&gg, &[(Rows, 1), (Context, 1024)], "ax8860_group_index");
    }
}

#[test]
fn sparse_layer_parity() {
    let [hc, hc_map, og, orank, ogin] = ["Hc", "HcMap", "OG", "OR", "OGI"].map(DimName::named);
    let dims = vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, 16),
        Dim::fixed(Hidden, 64),
        Dim::fixed(Heads, 4),
        Dim::fixed(KvHeads, 1),
        Dim::fixed(HeadDim, 32),
        Dim::fixed(SUB_DIM, 16),
        Dim::fixed(POOL_ST, 4),
        Dim::fixed(hc, 4),
        Dim::fixed(hc_map, 24),
        Dim::fixed(og, 2),
        Dim::fixed(orank, 16),
        Dim::fixed(ogin, 64),
        Dim::fixed(Experts, 8),
        Dim::fixed(TopK, 2),
    ];
    let m = Model::new(dims);
    let w = |n: &str, sh: Vec<DimExpr>| {
        m.weight(&[PathSeg::Field(n.into())], TensorType::new(sh, DType::F32))
    };
    let nrm =
        |n: &str, d: DimName| Norm::declare(&m, &mut vec![PathSeg::Field(n.into())], &[d.into()]);
    let [x, sk, sl, pos, eids] = m.entry(
        EntryKind::Step,
        [
            floats([Rows, Hidden]),
            floats([Heads]),
            ids([Rows]),
            ids([Rows]),
            ids([Rows, TopK]),
        ],
    );
    let swa_k = m.kept(TensorType::new(
        [Seqs, Context, KvHeads, HeadDim],
        DType::F32,
    ));
    let pool_st = m.kept(TensorType::new([Seqs, POOL_ST, HeadDim], DType::F32));
    let comp_k = m.kept(TensorType::new([Seqs, Context, SUB_DIM], DType::F32));
    let state = x
        .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
        .expand(1, hc);
    let raw_hc = state
        .reshape(vec![Rows.into(), hc * Hidden])
        .rms(1e-6)
        .matmul_rows(&w("hc_fn", vec![hc_map.into(), hc * Hidden]));
    let pre = raw_hc.slice(1, 0u64, hc).act(Act::Sigmoid).shift(1e-6);
    let post = raw_hc.slice(1, hc, hc).act(Act::Sigmoid).scale(2.0);
    let comb = raw_hc
        .slice(1, 8u64, 16u64)
        .reshape([Rows, hc, hc])
        .softmax()
        .shift(1e-6)
        .permute(&[0, 2, 1])
        .unit_sum();
    let h = state.mix(1, &pre).rms_norm(&nrm("an", Hidden), 1e-6);
    let q = h
        .matmul_rows(&w("wq", vec![Heads * HeadDim, Hidden.into()]))
        .reshape([Rows, Heads, HeadDim])
        .rope(&pos, 1e4, Pairs::Adjacent);
    let swa = h
        .matmul_rows(&w("wkv", vec![HeadDim.into(), Hidden.into()]))
        .rms_norm(&nrm("kvn", HeadDim), 1e-6)
        .reshape(vec![Rows.into(), 1u64.into(), HeadDim.into()])
        .append(&swa_k, [&sl, &pos]);
    let pk = h.matmul_rows(&w("ckv", vec![HeadDim.into(), Hidden.into()]));
    let pg = h.matmul_rows(&w("cg", vec![HeadDim.into(), Hidden.into()]));
    let pcfg = PoolKv {
        ratio: 2,
        eps: 1e-6,
        state: None,
    };
    let pooled = m.pool_kv_rows(
        pcfg,
        [&pk, &pg, nrm("cn", HeadDim).stored()],
        [&sl, &pos],
        &pool_st,
    );
    let comp = m.cache_comp(&comp_k, 2, &pooled, [&sl, &pos]);
    let iw = h
        .matmul_rows(&w("iw", vec![Heads.into(), Hidden.into()]))
        .scale(0.125);
    let scfg = SparseIndex {
        ratio: 2,
        topk: 4,
        cand_topk: 0,
        block_size: 0,
        cand_off: 0,
        has_cand: false,
        ragged: true,
    };
    let picked = m.sparse_index(scfg, [&q, &iw, &comp], None, Some([&sl, &pos]));
    let dcfg = DualAttend {
        window: 4,
        ratio: 2,
        scale: 0.18,
        topk: 4,
        ragged: true,
        no_sinks: false,
    };
    let ao = m.dual_attend(dcfg, [&q, &swa, &comp, &picked, &sk], Some([&sl, &pos]));
    let grouped = ao
        .reshape([Rows, og, ogin])
        .permute(&[1, 0, 2])
        .matmul_rows(&w("woa", vec![og.into(), orank.into(), ogin.into()]))
        .permute(&[1, 0, 2])
        .reshape(vec![Rows.into(), og * orank])
        .matmul_rows(&w("wob", vec![Hidden.into(), og * orank]));
    let mixed = comb.matmul_rows(&state.permute(&[0, 2, 1]));
    let mid = mixed.add(
        &grouped
            .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
            .expand(1, hc)
            .mul(
                &post
                    .reshape(vec![Rows.into(), hc.into(), 1u64.into()])
                    .expand(2, Hidden),
            ),
    );
    let mh = mid.mix(1, &pre).rms_norm(&nrm("fn", Hidden), 1e-6);
    let scores = mh
        .matmul_rows(&w("rt", vec![Experts.into(), Hidden.into()]))
        .act(Act::Softplus)
        .scale(f32::from_bits(227u32 << 23))
        .act(Act::SignedSqrt)
        .scale(f32::from_bits(77u32 << 23));
    let egates = scores.take(&eids).unit_sum().scale(1.5);
    let g_e = mh
        .matmul_rows(&w("eg", vec![Hidden.into(), Hidden.into()]))
        .act(Act::Silu)
        .min(10.0);
    let u_e = mh
        .matmul_rows(&w("eu", vec![Hidden.into(), Hidden.into()]))
        .min(10.0)
        .max(-10.0);
    let routed = g_e
        .mul(&u_e)
        .matmul_rows(&w("ed", vec![Hidden.into(), Hidden.into()]))
        .add(&egates.matmul_rows(&w("ep", vec![Hidden.into(), TopK.into()])));
    let g = m.finish([(Role::Logits, &mid.mean(1).add(&routed))]);
    let dev = device(bf16_pins());
    let (mut p, mut next) = (Parity::new(&g, bf16_pins()), [0u32; 2]);
    for rows in [4u64, 2, 1] {
        let sizes = [(Rows, rows), (Context, 16)];
        let mut ins = p.inputs(&sizes);
        [ins[2], ins[3]] = step_ids(rows as usize, 2, &mut next);
        ins[4] = Tensor::u32(
            vec![rows as usize, 2],
            (0..rows as u32 * 2).map(|i| i % 8).collect(),
        );
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        let used: Vec<_> = plan.steps.iter().map(|s| s.rule).collect();
        for need in [
            "ax8860_pool_kv",
            "ax8860_cache_comp",
            "ax8860_sparse_index",
            "ax8860_dual_attend",
            "ax8860_reduce",
            "ax8860_gemm",
            "ax8860_view",
            "ax8860_extra_row",
            "ax8860_rope_adj",
        ] {
            assert!(used.contains(&need), "missing {need}");
        }
        assert!(p.step(&sizes, &ins, &used) < 0.02);
    }
}

#[test]
fn hybrid_layer_parity() {
    let [hc, r, np] = ["Hc", "R", "N"].map(DimName::named);
    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, 16),
        Dim::fixed(Hidden, 32),
        Dim::fixed(Heads, 2),
        Dim::fixed(KvHeads, 1),
        Dim::fixed(HeadDim, 16),
        Dim::fixed(r, 8),
        Dim::fixed(np, 8),
        Dim::fixed(hc, 2),
    ]);
    let w = |n: &str, sh: Vec<DimExpr>| {
        m.weight(&[PathSeg::Field(n.into())], TensorType::new(sh, DType::F32))
    };
    let [x, sl, pos] = m.entry(
        EntryKind::Step,
        [floats([Rows, Hidden]), ids([Rows]), ids([Rows])],
    );
    let kk = m.kept(TensorType::new(
        [Seqs, Context, KvHeads, HeadDim],
        DType::F32,
    ));
    let vk = m.kept(TensorType::new(
        [Seqs, Context, KvHeads, HeadDim],
        DType::F32,
    ));
    let hyp = x
        .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
        .expand(1, hc);
    let h = hyp.mean(1);
    let qg = h
        .matmul_rows(&w("fq", vec![Heads * HeadDim * 2u64, Hidden.into()]))
        .reshape(vec![Rows.into(), Heads.into(), HeadDim * 2u64]);
    let (fq, fg) = (
        qg.slice(2, 0u64, HeadDim),
        qg.slice(2, HeadDim, HeadDim).act(Act::Sigmoid),
    );
    let fk = h
        .matmul_rows(&w("fk", vec![KvHeads * HeadDim, Hidden.into()]))
        .reshape([Rows, KvHeads, HeadDim]);
    let fv = h
        .matmul_rows(&w("fv", vec![KvHeads * HeadDim, Hidden.into()]))
        .reshape([Rows, KvHeads, HeadDim]);
    let rot = |u: &tessera_trace::Tensor| {
        u.slice(2, 0u64, r)
            .rope(&pos, 1e4, Pairs::Halves)
            .concat(&u.slice(2, r, np))
    };
    let (ka, va) = (
        rot(&fk).append(&kk, [&sl, &pos]),
        fv.append(&vk, [&sl, &pos]),
    );
    let ay = m
        .attend_rows(Mask::Causal, 0.25, [&rot(&fq), &ka, &va], [&sl, &pos], None)
        .mul(&fg)
        .reshape(vec![Rows.into(), Heads * HeadDim])
        .matmul_rows(&w("fo", vec![Hidden.into(), Heads * HeadDim]));
    let g = m.finish([(Role::Logits, &h.add(&ay))]);
    let dev = device(bf16_pins());
    let (mut p, mut next) = (Parity::new(&g, bf16_pins()), [0u32; 2]);
    for rows in [4u64, 2, 1] {
        let sizes = [(Rows, rows), (Context, 16)];
        let mut ins = p.inputs(&sizes);
        [ins[1], ins[2]] = step_ids(rows as usize, 2, &mut next);
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        let used: Vec<_> = plan.steps.iter().map(|s| s.rule).collect();
        for need in [
            "ax8860_view",
            "ax8860_rope",
            "ax8860_attention",
            "ax8860_reduce",
        ] {
            assert!(used.contains(&need), "missing {need}");
        }
        assert!(p.step(&sizes, &ins, &used) < 0.015);
    }
}

#[test]
fn qsa_gather_parity() {
    let blk_d = DimName::named("BlkD");
    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, 16),
        Dim::fixed(Heads, 2),
        Dim::fixed(HeadDim, 16),
        Dim::fixed(blk_d, 4),
    ]);
    let kk = m.kept(TensorType::new([Seqs, Context, HeadDim], DType::F32));
    let bk = m.kept(TensorType::new([Seqs, Context, blk_d], DType::F32));
    let [q, k, kn, sl, pos] = m.entry(
        EntryKind::Step,
        [
            floats([Rows, Heads, HeadDim]),
            floats([Rows, HeadDim]),
            floats([HeadDim]),
            ids([Rows]),
            ids([Rows]),
        ],
    );
    let ka = k.append(&kk, [&sl, &pos]);
    let op = Qsa {
        compress: 4,
        budget: 8,
        rotary: 8,
        theta: 1e4,
        eps: 1e-6,
        ragged: true,
        mrope: None,
        block_cache: None,
    };
    let ids_out = m.qsa_rows_cached(op, [&q, &ka, &kn], [&sl, &pos], &bk);
    let gathered = ka.gather(&sl);
    let g = m.finish([(Role::Tokens, &ids_out), (Role::Logits, &gathered)]);
    for pins in [Pins::default(), bf16_pins()] {
        let dev = device(pins.clone());
        let (mut p, mut next) = (Parity::new(&g, pins), [0u32; 2]);
        for rows in [8u64, 8, 8] {
            let mut ins = p.inputs(&[(Rows, rows), (Context, 16)]);
            [ins[3], ins[4]] = step_ids(rows as usize, 2, &mut next);
            let ctx = u64::from(next[0].max(next[1]));
            let sizes = [(Rows, rows), (Context, ctx)];
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            let used: Vec<_> = plan.steps.iter().map(|s| s.rule).collect();
            for need in ["ax8860_append", "ax8860_qsa", "ax8860_kept_gather"] {
                assert!(used.contains(&need), "missing {need}");
            }
            let err = p.step(&sizes, &ins, &used);
            assert!(err < 0.005, "qsa_gather ctx={ctx} err={err}");
        }
    }
    for (rows_n, ctx_n) in [(1u64, 256u64), (16, 256), (16, 1024)] {
        let mq = Model::new(vec![
            Dim::bounded(Rows, rows_n),
            Dim::fixed(Seqs, rows_n),
            Dim::bounded(Context, ctx_n),
            Dim::fixed(Heads, 8),
            Dim::fixed(HeadDim, 64),
        ]);
        let kk = mq.kept(TensorType::new([Seqs, Context, HeadDim], DType::F32));
        let ep = [
            floats([Rows, Heads, HeadDim]),
            floats([Rows, HeadDim]),
            floats([HeadDim]),
            ids([Rows]),
            ids([Rows]),
        ];
        let [q, k, kn, sl, pos] = mq.entry(EntryKind::Step, ep);
        let ka = k.append(&kk, [&sl, &pos]);
        let qop = Qsa {
            compress: 8,
            budget: 24,
            rotary: 32,
            theta: 1e4,
            eps: 1e-6,
            ragged: true,
            mrope: None,
            block_cache: None,
        };
        let gq = mq.finish([(Role::Tokens, &mq.qsa_rows(qop, [&q, &ka, &kn], [&sl, &pos]))]);
        check_axmodel(&gq, &[(Rows, rows_n), (Context, ctx_n)], "ax8860_qsa");
    }
}
