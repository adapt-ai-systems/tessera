//! Dual-bank sparse and window attention lowering rule for AX8860P.

use crate::kept::{KeptOut, SparseKernel, axk_with_ids, fp32_flag, pick_cores, resolve_comp};
use tessera_ax8860_axk::{Axk, Const, LACKS};
use tessera_graph::Op;
use tessera_lower::form::{kv_read, plain, writable};
use tessera_lower::{Draft, Load, Ops, Read, T, Term, Tree, plan_target};

static KERNEL: Axk = axk_with_ids(include_str!("dual_attend.axk"));
const PRODUCT_KEYS: usize = 128;
const BEAT_BYTES: usize = 32;
const DIM_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_dual_attend" as DualTune;
    q_tile = 32, knob 1..=1024;
    products = 4, knob 1..=64;
    pick_products = 4, knob 1..=64;
    core_heads = 4, knob 1..=1024;
    by_row = 1, knob 0..=1;
    max_cores = 4, knob 1..=4;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::DualAttend(cfg)) = &node.term else {
        return None;
    };
    let (&q, &swa, &comp, &ids) = (
        node.args.first()?,
        node.args.get(1)?,
        node.args.get(2)?,
        node.args.get(3)?,
    );
    let sinks = if cfg.no_sinks {
        None
    } else {
        Some(*node.args.get(4)?)
    };
    let off = 5 - usize::from(cfg.no_sinks);
    let id_stride = *tree.node(ids).shape.last()?;
    if tree.node(ids).form.name() != "u32"
        || cfg.ratio == 0
        || cfg.window == 0
        || !cfg.scale.is_finite()
    {
        return None;
    }
    let topk = if cfg.topk > 0 {
        (cfg.topk as usize).min(id_stride)
    } else {
        id_stride
    };
    let ratio = cfg.ratio as usize;
    let window = cfg.window as usize;

    let (
        seqs,
        batch,
        heads,
        dim,
        swa_ctx,
        swa_keys,
        ring_swa,
        comp_ctx,
        comp_read,
        dep,
        swa_form,
        comp_form,
    ) = if cfg.ragged {
        let &[rows, h, d] = &tree.node(q).shape[..] else {
            return None;
        };
        let sn = tree.node(swa);
        let &[s, _, _, _] = &sn.shape[..] else {
            return None;
        };
        let Term::Op(Op::Append(swa_i)) = sn.term else {
            return None;
        };
        let (_, swa_kept, s_ctx) = tree.kept_layout(swa_i)?;
        let ring = swa_kept.name() == "ring";
        if (!ring && swa_kept.name() != "dense") || s_ctx == 0 {
            return None;
        }
        let (c_ctx, c_read, dep, c_form) = resolve_comp(tree, comp)?;
        if !c_ctx.is_multiple_of(ratio) {
            return None;
        }
        let s_keys = if ring {
            sn.extents[1].most()
        } else {
            sn.extents[1].most().min(s_ctx)
        };
        (
            s,
            rows,
            h,
            d,
            s_ctx,
            s_keys,
            ring,
            c_ctx,
            c_read,
            dep,
            kv_read(sn.form),
            c_form,
        )
    } else {
        let &[s, ctx, h, d] = &tree.node(q).shape[..] else {
            return None;
        };
        (
            s,
            ctx,
            h,
            d,
            ctx,
            ctx,
            false,
            ctx,
            Read::Node(comp),
            None,
            plain(tree.node(swa).form),
            plain(tree.node(comp).form),
        )
    };
    if seqs == 0
        || batch == 0
        || heads == 0
        || dim == 0
        || !dim.is_multiple_of(DIM_STEP)
        || swa_keys == 0
        || comp_ctx == 0
        || (topk > 0 && id_stride == 0)
    {
        return None;
    }
    let q_form = plain(tree.node(q).form);
    let out_form = writable(node.form);
    let (fq, fs, fc, fo) = (
        fp32_flag(q_form)?,
        fp32_flag(swa_form)?,
        fp32_flag(comp_form)?,
        fp32_flag(out_form)?,
    );
    let fsk = match sinks {
        Some(sk) => fp32_flag(plain(tree.node(sk).form))?,
        None => 1,
    };
    let (sl, pos) = if cfg.ragged {
        let [s, p] = [*node.args.get(off)?, *node.args.get(off + 1)?];
        if tree.node(s).form.name() != "u32" || tree.node(p).form.name() != "u32" {
            return None;
        }
        (Some(s), Some(p))
    } else {
        (None, None)
    };
    let total_rows = if cfg.ragged { batch } else { seqs * batch };
    let tune = DualTune::at(&tree.knobs, plan_target(tree, total_rows));
    let head_cores = pick_cores(heads, tune.core_heads(), tune.max_cores());
    let row_cores = pick_cores(total_rows, 4, tune.max_cores());
    let want_row = tune.by_row() != 0 && row_cores > 1;
    let consts = [("scale", Const::Value(cfg.scale))];
    let max_prods = swa_keys.div_ceil(PRODUCT_KEYS).min(tune.products()).max(1);
    let max_pick = topk
        .max(1)
        .div_ceil(PRODUCT_KEYS)
        .min(tune.pick_products())
        .max(1);
    let compile_mode = |nc: usize, br: usize| {
        let base = [
            ("n_cores", nc),
            ("by_row", br),
            ("ragged", usize::from(cfg.ragged)),
            ("slots", seqs),
            ("batch", batch),
            ("heads", heads),
            ("dim", dim),
            ("swa_ctx", swa_ctx),
            ("swa_keys", swa_keys),
            ("ring_swa", usize::from(ring_swa)),
            ("comp_ctx", comp_ctx),
            ("window", window),
            ("ratio", ratio),
            ("id_stride", id_stride),
            ("topk", topk),
            ("no_sinks", usize::from(cfg.no_sinks)),
            ("fp32_q", fq),
            ("fp32_swa", fs),
            ("fp32_comp", fc),
            ("fp32_sinks", fsk),
            ("fp32_out", fo),
        ];
        let own_r = if br == 1 {
            total_rows.div_ceil(nc)
        } else {
            total_rows
        };
        let max_qt = own_r.min(tune.q_tile());
        let halves = std::iter::successors(Some(max_qt), |n| (*n > 1).then_some(n / 2));
        halves.into_iter().find_map(|qt| {
            let mut p = base.to_vec();
            p.push(("q_tile", qt));
            p.push(("pick_products", max_pick));
            KERNEL.largest_with(tree, &p, &consts, "products", max_prods)
        })
    };
    let (cores, text) = if want_row && let Some((t, _)) = compile_mode(row_cores, 1) {
        (row_cores, t)
    } else {
        (head_cores, compile_mode(head_cores, 0)?.0)
    };

    let mut reads = vec![Read::Node(q), Read::Node(swa), comp_read, Read::Node(ids)];
    let mut read_forms = vec![q_form, swa_form, comp_form, tree.node(ids).form];
    if let Some(sk) = sinks {
        reads.push(Read::Node(sk));
        read_forms.push(plain(tree.node(sk).form));
    }
    if let (Some(s), Some(p)) = (sl, pos) {
        reads.extend([Read::Node(s), Read::Node(p)]);
        read_forms.extend([tree.node(s).form, tree.node(p).form]);
    }
    let skip_tail = usize::from(dep.is_some());
    if let Some(d) = dep {
        reads.push(d);
        read_forms.push(tree.node(comp).form);
    }
    let seen = window + topk;
    let out_len = total_rows * heads * dim;
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![
            q_form.bytes(out_len) as f64,
            swa_form.bytes(total_rows * window * dim) as f64,
            comp_form.bytes(total_rows * topk * dim) as f64,
        ],
        trip: Ops {
            float: (4 * PRODUCT_KEYS) as f64,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (out_len * seen).div_ceil(PRODUCT_KEYS * cores) as f64,
        group: 1,
        threads: cores,
        written: out_form.bytes(out_len) as f64,
        ..Load::default()
    };
    let kernel = SparseKernel {
        name: "ax8860_dual_attend",
        text,
        sizes: vec![seqs, total_rows, heads, dim, window, topk],
        work: out_len * seen * 2,
        reads: read_forms,
        skip_tail,
        writes: vec![out_form],
        kept_out: KeptOut::None,
        commit_text: None,
        load,
    };
    Some(vec![Draft::new(kernel, reads, out_len)])
}

tessera_lower::rule!("ax8860_dual_attend", propose, lacks = LACKS);
