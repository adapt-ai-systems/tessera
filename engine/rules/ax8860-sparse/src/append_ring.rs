//! Ring-buffer KV append rule for sliding-window caches on AX8860P.

use crate::kept::{axk_with_ids, fp32_flag};
use tessera_ax8860_axk::{AxKernel, Axk, LACKS};
use tessera_graph::Op;
use tessera_lower::{Draft, Load, Ops, T, Term, Tree, plan_target};

static KERNEL: Axk = axk_with_ids(include_str!("append_ring.axk"));
const BEAT_BYTES: usize = 32;

tessera_lower::knob_table! {
    kernel "ax8860_append_ring" as RingTune;
    rows = 64, knob 1..=1024;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Append(index)) = node.term else {
        return None;
    };
    let (_, layout, cap) = tree.kept_layout(index)?;
    if layout.name() != "ring" || cap == 0 {
        return None;
    }
    let &[x, slots, positions] = &node.args[..] else {
        return None;
    };
    if tree.node(slots).form.name() != "u32" || tree.node(positions).form.name() != "u32" {
        return None;
    }
    let (x_form, form) = (tree.node(x).form, node.form);
    if node.shape.len() < 2 || node.shape[0] == 0 {
        return None;
    }
    let width: usize = node.shape[2..].iter().product();
    if width == 0 || !form.bytes(width).is_multiple_of(BEAT_BYTES) {
        return None;
    }
    let len = tree.elements(x);
    if len == 0 || !len.is_multiple_of(width) {
        return None;
    }
    let batch = len / width;
    let tune = RingTune::at(&tree.knobs, plan_target(tree, batch));
    let params = [
        ("batch", batch),
        ("width", width),
        ("slots", node.shape[0]),
        ("cap", cap),
        ("fp32_rows", fp32_flag(x_form)?),
        ("fp32_kept", fp32_flag(form)?),
    ];
    let (text, _) = KERNEL.largest(tree, &params, "rows", batch.min(tune.rows()))?;
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![x_form.bytes(len) as f64, (8 * batch) as f64],
        trip: Ops {
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: form.bytes(len).div_ceil(BEAT_BYTES) as f64,
        group: 1,
        threads: 1,
        written: form.bytes(len) as f64,
        ..Load::default()
    };
    let kernel = AxKernel {
        name: "ax8860_append_ring",
        text,
        sizes: vec![batch, width, cap],
        work: len,
        reads: vec![x_form, tree.node(slots).form, tree.node(positions).form],
        writes: vec![form],
        load,
    };
    Some(vec![Draft::new(kernel, [x, slots, positions], len)])
}

tessera_lower::rule!("ax8860_append_ring", propose, lacks = LACKS);
