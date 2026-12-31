//! Gather from dense kept `Op::Append` buffers for AX8860P.

use crate::kept::{axk_with_ids, fp32_flag, pick_cores};
use tessera_ax8860_axk::{AxKernel, Axk, LACKS};
use tessera_graph::{Op, Select};
use tessera_lower::form::kv_read;
use tessera_lower::{Draft, Load, Ops, T, Term, Tree, plan_target};

static KERNEL: Axk = axk_with_ids(include_str!("kept_gather.axk"));
const BEAT_BYTES: usize = 32;
const F_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_kept_gather" as KeptGatherTune;
    tile_f = 256, knob 16..=4096;
    tile_k = 16, knob 1..=1024;
    core_rows = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Select(Select::Gather)) {
        return None;
    }
    let (table, ids) = (node.args[0], node.args[1]);
    let Term::Op(Op::Append(ki)) = tree.node(table).term else {
        return None;
    };
    if tree.node(ids).form.name() != "u32" {
        return None;
    }
    let (_, layout, context) = tree.kept_layout(ki)?;
    if layout.name() != "dense" || context == 0 {
        return None;
    }
    let tnode = tree.node(table);
    let slots = *tnode.shape.first()?;
    let keys = *tnode.shape.get(1)?;
    let rows = tree.elements(ids);
    let denom = slots.checked_mul(keys)?;
    let t_elems = tree.elements(table);
    if denom == 0 || !t_elems.is_multiple_of(denom) || keys > context {
        return None;
    }
    let feat = t_elems / denom;
    if rows == 0 || feat == 0 {
        return None;
    }
    let tform = kv_read(tnode.form);
    let (ft, fo) = (fp32_flag(tform)?, fp32_flag(node.form)?);
    let tune = KeptGatherTune::at(&tree.knobs, plan_target(tree, rows));
    let cores = pick_cores(rows, tune.core_rows(), tune.max_cores());
    let tile_k = tune.tile_k().min(keys);
    let params = [
        ("n_cores", cores),
        ("rows", rows),
        ("slots", slots),
        ("context", context),
        ("keys", keys),
        ("feat", feat),
        ("tile_k", tile_k),
        ("fp32_table", ft),
        ("fp32_out", fo),
    ];
    let max_f = tune.tile_f().min(feat.next_multiple_of(F_STEP));
    let (text, _) = KERNEL.largest(tree, &params, "tile_f", max_f)?;

    let out_len = rows * keys * feat;
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![
            tform.bytes(slots * context * feat) as f64,
            (4 * rows) as f64,
        ],
        trip: Ops {
            float: 8.0,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (out_len * slots).div_ceil(8 * cores) as f64,
        group: 1,
        threads: cores,
        written: node.form.bytes(out_len) as f64,
        ..Load::default()
    };
    let kernel = AxKernel {
        name: "ax8860_kept_gather",
        text,
        sizes: vec![rows, slots, context, keys, feat],
        work: out_len * slots,
        reads: vec![tform, tree.node(ids).form],
        writes: vec![node.form],
        load,
    };
    Some(vec![Draft::new(kernel, [table, ids], out_len)])
}

tessera_lower::rule!("ax8860_kept_gather", propose, lacks = LACKS);
