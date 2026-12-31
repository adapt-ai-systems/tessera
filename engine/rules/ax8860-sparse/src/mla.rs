//! MLA and extended attention lowering rule for AX8860P.

use crate::kept::{axk_with_ids, fp32_flag, pick_cores};
use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS};
use tessera_graph::{Mask, Op, View};
use tessera_lower::{Draft, Load, Ops, T, Term, Tree, plan_target};

static KERNEL: Axk = axk_with_ids(include_str!("mla.axk"));
const PRODUCT_KEYS: usize = 128;
const BEAT_BYTES: usize = 32;
const WIDTH_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_mla" as MlaTune;
    rows = 64, knob 1..=1024;
    products = 16, knob 1..=64;
    core_heads = 4, knob 1..=1024;
    by_row = 1, knob 0..=1;
    max_cores = 4, knob 1..=4;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let outer = tree.node(at);
    let (attend_t, sliced_out) = if let Term::Op(Op::View(View::Slice { axis: 2, start, .. })) =
        &outer.term
        && start.value(&tree.g.dims, &|d| tree.size(d)) == Some(0)
        && !tree.root(outer.args[0])
        && matches!(tree.node(outer.args[0]).term, Term::Op(Op::Attend(_)))
    {
        (outer.args[0], *outer.shape.last()?)
    } else {
        (at, 0)
    };
    let node = tree.node(attend_t);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return None;
    };
    if !a.ragged || a.tree || a.slot_bias || a.rel_bias || !a.scale.is_finite() {
        return None;
    }
    let window = match a.mask {
        Mask::Causal => 0usize,
        Mask::Back(w) => w as usize,
        _ => return None,
    };
    let [q, k, v, sl, pos] = [
        node.args[0],
        node.args[1],
        node.args[2],
        node.args[3],
        node.args[4],
    ];
    let (&[batch, heads, k_width], &[seqs, most, kv_heads, kw]) =
        (&tree.node(q).shape[..], &tree.node(k).shape[..])
    else {
        return None;
    };
    let &[v_seqs, _, v_kv, v_width] = &tree.node(v).shape[..] else {
        return None;
    };
    let out_width = if sliced_out > 0 { sliced_out } else { v_width };
    let extended = k_width != v_width || sliced_out > 0 || a.sinks || a.picked || window > 0;
    if !extended
        || kw != k_width
        || seqs == 0
        || v_seqs != seqs
        || v_kv != kv_heads
        || out_width > v_width
        || batch == 0
        || heads == 0
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || [k_width, v_width, out_width]
            .iter()
            .any(|&d| d == 0 || !d.is_multiple_of(WIDTH_STEP))
    {
        return None;
    }
    if tree.node(sl).form.name() != "u32" || tree.node(pos).form.name() != "u32" {
        return None;
    }
    let Term::Op(Op::Append(ki)) = tree.node(k).term else {
        return None;
    };
    let (_, kept, context) = tree.kept_layout(ki)?;
    let ring_kv = kept.name() == "ring";
    if (!ring_kv && kept.name() != "dense") || context == 0 {
        return None;
    }
    if let Term::Op(Op::Append(vi)) = tree.node(v).term {
        let (_, vk, vc) = tree.kept_layout(vi)?;
        if vk != kept || vc != context {
            return None;
        }
    }
    let keys = if ring_kv {
        tree.node(k).extents[1].most()
    } else {
        tree.node(k).extents[1].most().min(context)
    };
    let mut from = vec![q, k, v, sl, pos];
    let picks = match a.ids_arg() {
        Some(i) => {
            let ids = node.args[i];
            if tree.node(ids).form.name() != "u32" {
                return None;
            }
            from.push(ids);
            *tree.node(ids).shape.last()?
        }
        None => 1,
    };
    let fp32_sinks = match a.sinks_arg() {
        Some(i) => {
            let sk = node.args[i];
            from.push(sk);
            fp32_flag(tree.node(sk).form)?
        }
        None => 1,
    };
    let (fq, fk, fv, fo) = (
        fp32_flag(tree.node(q).form)?,
        fp32_flag(tree.node(k).form)?,
        fp32_flag(tree.node(v).form)?,
        fp32_flag(outer.form)?,
    );
    let tune = MlaTune::at(&tree.knobs, plan_target(tree, batch));
    let head_cores = pick_cores(heads, tune.core_heads(), tune.max_cores());
    let row_cores = pick_cores(batch, 4, tune.max_cores());
    let want_row = tune.by_row() != 0 && row_cores > 1;
    let consts = [("scale", Const::Value(a.scale))];
    let seen = if a.picked { picks } else { keys };
    if keys == 0 || seen == 0 {
        return None;
    }
    let max_prods = seen.div_ceil(PRODUCT_KEYS).min(tune.products());
    let compile_mode = |nc: usize, br: usize| {
        let params = [
            ("n_cores", nc),
            ("by_row", br),
            ("batch", batch),
            ("heads", heads),
            ("kv_heads", kv_heads),
            ("k_width", k_width),
            ("v_width", v_width),
            ("out_width", out_width),
            ("slots", seqs),
            ("context", context),
            ("keys", keys),
            ("window", window),
            ("ring_kv", usize::from(ring_kv)),
            ("has_sinks", usize::from(a.sinks)),
            ("picked", usize::from(a.picked)),
            ("picks", picks),
            ("fp32_q", fq),
            ("fp32_k", fk),
            ("fp32_v", fv),
            ("fp32_sinks", fp32_sinks),
            ("fp32_out", fo),
        ];
        let own_r = if br == 1 { batch.div_ceil(nc) } else { batch };
        let max_rows = own_r.min(tune.rows());
        let halves = std::iter::successors(Some(max_rows), |n| (*n > 1).then_some(n / 2));
        halves.into_iter().find_map(|r| {
            let mut p = params.to_vec();
            p.push(("rows", r));
            KERNEL.largest_with(tree, &p, &consts, "products", max_prods)
        })
    };
    let (cores, text) = if want_row && let Some((t, _)) = compile_mode(row_cores, 1) {
        (row_cores, t)
    } else {
        (head_cores, compile_mode(head_cores, 0)?.0)
    };

    let reads: Vec<_> = from.iter().map(|&t| tree.node(t).form).collect();
    let len = batch * heads * out_width;
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![
            reads[0].bytes(batch * heads * k_width) as f64,
            reads[1].bytes(most * kv_heads * k_width) as f64,
            reads[2].bytes(most * kv_heads * out_width) as f64,
        ],
        trip: Ops {
            float: (4 * PRODUCT_KEYS) as f64,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (batch * heads * (k_width + out_width) * seen).div_ceil(PRODUCT_KEYS * cores) as f64,
        group: 1,
        threads: cores,
        written: outer.form.bytes(len) as f64,
        ..Load::default()
    };
    let kernel = AxKernel {
        name: "ax8860_mla",
        text,
        sizes: vec![batch, heads, kv_heads, k_width, out_width, seen],
        work: batch * heads * seen * (k_width + out_width),
        reads,
        writes: vec![outer.form],
        load,
    };
    Some(vec![Draft::new(kernel, from, len)])
}

tessera_lower::rule!("ax8860_mla", propose, lacks = LACKS);
