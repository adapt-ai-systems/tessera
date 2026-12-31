//! Compressed block sparse attention (`Op::Qsa`) indexer rule for AX8860P.

use crate::kept::{
    KeptOut, SparseKernel, axk_with_ids, compile_tiered, fp32_flag, hswap_words, pick_cores,
    tail_mask, turn_words_halves,
};
use tessera_ax8860_axk::{Axk, Const, LACKS};
use tessera_graph::Op;
use tessera_lower::form::{U32_FORM, kv_read, plain};
use tessera_lower::{Draft, Keeping, Load, Ops, Read, T, Term, Tree, plan_target};

static KERNEL: Axk = axk_with_ids(include_str!("qsa.axk"));
const BEAT_BYTES: usize = 32;
const STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_qsa" as QsaTune;
    bk_tile = 16, knob 1..=128;
    seg_blocks = 8, knob 1..=1024;
    seg_picks = 4, knob 1..=1024;
    seg_rows = 16, knob 1..=1024;
    core_rows = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

fn fbits(v: f32) -> i32 {
    v.to_bits().cast_signed()
}

fn seq_words(n: usize, scale: usize) -> Vec<i32> {
    (0..n.max(1)).map(|i| fbits((i * scale) as f32)).collect()
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Qsa(op)) = node.term else {
        return None;
    };
    if op.mrope.is_some() {
        return None;
    }
    let [q, k, kn] = [node.args[0], node.args[1], node.args[2]];
    let &[slots, keys, dim] = &tree.node(k).shape[..] else {
        return None;
    };
    let compress = op.compress as usize;
    let picks = op.picks() as usize;
    let rotary = op.rotary as usize;
    if compress == 0
        || picks == 0
        || slots == 0
        || keys < compress
        || dim == 0
        || rotary > dim
        || rotary > 128
        || !rotary.is_multiple_of(2)
        || !op.eps.is_finite()
        || (rotary > 0 && (!op.theta.is_finite() || op.theta <= 0.0))
    {
        return None;
    }
    let block_topk = (op.budget / op.compress) as usize;
    let (rows, queries, heads, context, k_form) = if op.ragged {
        let &[rows, heads, qd] = &tree.node(q).shape[..] else {
            return None;
        };
        if qd != dim {
            return None;
        }
        let (ctx, kf) = if let Term::Op(Op::Append(ki)) = tree.node(k).term {
            let (_, layout, ctx) = tree.kept_layout(ki)?;
            if layout.name() != "dense" || ctx == 0 {
                return None;
            }
            (ctx, kv_read(tree.node(k).form))
        } else {
            (keys, plain(tree.node(k).form))
        };
        (rows, 1usize, heads, ctx, kf)
    } else {
        let &[qs, queries, heads, qd] = &tree.node(q).shape[..] else {
            return None;
        };
        if qs != slots || qd != dim {
            return None;
        }
        (
            slots * queries,
            queries,
            heads,
            keys,
            plain(tree.node(k).form),
        )
    };
    if rows == 0 || heads == 0 || !context.is_multiple_of(compress) {
        return None;
    }

    let (qf, knf) = (plain(tree.node(q).form), plain(tree.node(kn).form));
    let (fq, fk, fkn) = (fp32_flag(qf)?, fp32_flag(k_form)?, fp32_flag(knf)?);
    let cached_bk = if op.ragged {
        op.block_cache.filter(|&bk| {
            dim.is_multiple_of(compress)
                && tree
                    .kept_layout(bk)
                    .is_some_and(|(_, l, c)| l.name() == "dense" && c == context)
        })
    } else {
        None
    };
    let (has_cache, bk_form, fbk) = match cached_bk {
        Some(bk) => {
            let f = kv_read(tree.kept_row_form(bk));
            (1usize, Some(f), fp32_flag(f)?)
        }
        None => (0usize, None, 1usize),
    };

    let tune = QsaTune::at(&tree.knobs, plan_target(tree, rows));
    let cores = if has_cache == 0 {
        pick_cores(rows, tune.core_rows(), tune.max_cores())
    } else {
        1
    };
    let blocks = keys / compress;
    let d_pad = dim.next_multiple_of(STEP);
    let r_pad = rotary.next_multiple_of(STEP).max(STEP);
    let b_pad = blocks.next_multiple_of(STEP).max(STEP);
    let p_pad = picks.next_multiple_of(STEP);
    let fast_slot = op.ragged && has_cache == 0 && rows == slots;
    let base_params = [
        ("n_cores", cores),
        ("ragged", usize::from(op.ragged)),
        ("fast_slot", usize::from(fast_slot)),
        ("has_cache", has_cache),
        ("slots", slots),
        ("rows", rows),
        ("queries", queries),
        ("context", context),
        ("keys", keys),
        ("heads", heads),
        ("dim", dim),
        ("compress", compress),
        ("block_topk", block_topk),
        ("picks", picks),
        ("rotary", rotary),
        ("fp32_q", fq),
        ("fp32_k", fk),
        ("fp32_kn", fkn),
        ("fp32_bk", fbk),
    ];
    let rot_mask: Vec<i32> = (0..r_pad)
        .map(|i| fbits(if i < rotary { 1.0 } else { 0.0 }))
        .collect();
    let consts = [
        ("inv_dim", Const::Value(1.0 / dim as f32)),
        ("eps_word", Const::Words(vec![fbits(op.eps)])),
        ("dim_mask", Const::Words(tail_mask(dim, d_pad))),
        ("rot_mask", Const::Words(rot_mask)),
        (
            "turn_words",
            Const::Words(turn_words_halves(rotary, r_pad, op.theta)),
        ),
        ("hswap_words", Const::Words(hswap_words(rotary, r_pad))),
        ("blk_idx_words", Const::Words(seq_words(b_pad, 1))),
        ("pick_idx_words", Const::Words(seq_words(p_pad, 1))),
    ];
    let keeping = cached_bk.map(|_| tree.keeping());
    let copy_cache = usize::from(keeping == Some(Keeping::Peeks));
    let mut p0 = base_params.to_vec();
    p0.push(("copy_cache", copy_cache));
    let max_bt = if has_cache == 0 {
        tune.bk_tile().min(blocks.max(1))
    } else {
        1
    };
    let max_sb = tune.seg_blocks().min(blocks.max(1));
    let max_sp = tune.seg_picks().min(block_topk.max(1));
    let max_sr = if has_cache == 1 {
        tune.seg_rows().min(rows)
    } else {
        1
    };
    let (text, sb, [bt, sp, sr]) = compile_tiered(
        &KERNEL,
        tree,
        &p0,
        &consts,
        [
            ("bk_tile", max_bt),
            ("seg_picks", max_sp),
            ("seg_rows", max_sr),
        ],
        ("seg_blocks", max_sb),
    )?;

    let mut reads = vec![Read::Node(q), Read::Node(k), Read::Node(kn)];
    let mut read_forms = vec![qf, k_form, knf];
    if op.ragged {
        let (sl, pos) = (*node.args.get(3)?, *node.args.get(4)?);
        if tree.node(sl).form.name() != "u32" || tree.node(pos).form.name() != "u32" {
            return None;
        }
        if !fast_slot {
            reads.push(Read::Node(sl));
            read_forms.push(U32_FORM);
        }
        reads.push(Read::Node(pos));
        read_forms.push(U32_FORM);
    }
    let mut writes = vec![U32_FORM];
    let (kept_out, commit_text) = match cached_bk {
        Some(bk) => {
            let ct = if keeping == Some(Keeping::Peeks) {
                let mut pc = base_params.to_vec();
                pc.extend([
                    ("copy_cache", 0),
                    ("bk_tile", bt),
                    ("seg_picks", sp),
                    ("seg_rows", sr),
                ]);
                Some(KERNEL.largest_with(tree, &pc, &consts, "seg_blocks", sb)?.0)
            } else {
                None
            };
            reads.push(Read::Kept(bk));
            let bf = bk_form?;
            read_forms.push(bf);
            writes.push(bf);
            (KeptOut::Single(keeping?), ct)
        }
        None => (KeptOut::None, None),
    };
    let out_len = rows * picks;
    let work = rows * blocks * heads * dim;
    let read_bytes: Vec<f64> = vec![
        qf.bytes(rows * heads * dim) as f64,
        k_form.bytes(slots * context * dim) as f64,
        knf.bytes(dim) as f64,
    ];
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: read_bytes,
        trip: Ops {
            float: 16.0,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: work.div_ceil(16 * cores) as f64,
        group: 1,
        threads: cores,
        written: U32_FORM.bytes(out_len) as f64,
        ..Load::default()
    };
    let kernel = SparseKernel {
        name: "ax8860_qsa",
        text,
        sizes: vec![rows, slots, blocks, heads, dim, picks],
        work,
        reads: read_forms,
        skip_tail: 0,
        writes,
        kept_out,
        commit_text,
        load,
    };
    Some(vec![Draft::new(kernel, reads, out_len)])
}

tessera_lower::rule!("ax8860_qsa", propose, lacks = LACKS);
