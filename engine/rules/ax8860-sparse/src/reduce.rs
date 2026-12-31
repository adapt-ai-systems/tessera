//! Axis reduction rules (`Mix`, `Mean`, `Max`) for mHC and HyperConn.

use crate::kept::{fp32_flag, pick_cores};
use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS};
use tessera_graph::Op;
use tessera_lower::{Draft, Load, Ops, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::new(include_str!("reduce.axk"));
const BEAT_BYTES: usize = 32;
const INNER_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_reduce" as ReduceTune;
    tile_i = 512, knob 16..=4096;
    core_rows = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let (axis, mode, name, w_opt) = match node.term {
        Term::Op(Op::Mix(ax)) => (ax as usize, 0usize, "ax8860_mix", Some(*node.args.get(1)?)),
        Term::Op(Op::Mean(ax)) => (ax as usize, 1usize, "ax8860_mean", None),
        Term::Op(Op::Max(ax)) => (ax as usize, 2usize, "ax8860_max", None),
        _ => return None,
    };
    let x = node.args[0];
    let xn = tree.node(x);
    if axis >= xn.shape.len() {
        return None;
    }
    let outer: usize = xn.shape[..axis].iter().product();
    let count = xn.shape[axis];
    let inner: usize = xn.shape[axis + 1..].iter().product();
    if outer == 0 || count == 0 || inner == 0 {
        return None;
    }
    let (fx, fo) = (fp32_flag(xn.form)?, fp32_flag(node.form)?);
    let fw = match w_opt {
        Some(w) => fp32_flag(tree.node(w).form)?,
        None => 1,
    };
    let tune = ReduceTune::at(&tree.knobs, plan_target(tree, outer));
    let cores = pick_cores(outer, tune.core_rows(), tune.max_cores());
    let params = [
        ("n_cores", cores),
        ("outer", outer),
        ("count", count),
        ("inner", inner),
        ("mode", mode),
        ("fp32_x", fx),
        ("fp32_w", fw),
        ("fp32_out", fo),
    ];
    let consts = [("inv_count", Const::Value(1.0 / count as f32))];
    let max_i = tune.tile_i().min(inner.next_multiple_of(INNER_STEP));
    let (text, _) = KERNEL.largest_with(tree, &params, &consts, "tile_i", max_i)?;

    let mut reads = vec![x];
    let mut read_forms = vec![xn.form];
    let mut read_bytes = vec![xn.form.bytes(outer * count * inner) as f64];
    if let Some(w) = w_opt {
        let wf = tree.node(w).form;
        reads.push(w);
        read_forms.push(wf);
        read_bytes.push(wf.bytes(outer * count) as f64);
    }
    let out_len = outer * inner;
    let work = out_len * count * if mode == 0 { 2 } else { 1 };
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: read_bytes,
        trip: Ops {
            float: (count * 8) as f64,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (out_len * count).div_ceil(8 * cores) as f64,
        group: 1,
        threads: cores,
        written: node.form.bytes(out_len) as f64,
        ..Load::default()
    };
    let kernel = AxKernel {
        name,
        text,
        sizes: vec![outer, count, inner, mode],
        work,
        reads: read_forms,
        writes: vec![node.form],
        load,
    };
    Some(vec![Draft::new(kernel, reads, out_len)])
}

tessera_lower::rule!("ax8860_reduce", propose, lacks = LACKS);
