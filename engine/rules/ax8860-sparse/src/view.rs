//! View rules (`Slice`, `Concat`, `Expand`, `Permute`) for AX8860P.

use crate::kept::pick_cores;
use tessera_ax8860_axk::{AxKernel, Axk, LACKS, is_bf16};
use tessera_graph::{Op, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Load, Ops, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::new(include_str!("view.axk"));
const BEAT_BYTES: usize = 32;
const INNER_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_view" as ViewTune;
    tile_w = 512, knob 16..=4096;
    core_outer = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

/// Element kind code: 0 = bf16, 1 = fp32, 2 = u32.
fn elem_kind(form: &dyn Stored) -> Option<usize> {
    if form.name() == "u32" {
        return Some(2);
    }
    is_bf16(form).map(|narrow| usize::from(!narrow))
}

/// Collapses `Permute` into `(outer, d0, d1, inner)` blocks.
fn perm_blocks(shape: &[usize], order: &[u32]) -> Option<(usize, usize, usize, usize)> {
    let n = shape.len();
    if order.len() != n {
        return None;
    }
    let mut active = Vec::new();
    let mut outer = 1usize;
    let mut inner = 1usize;
    let mut first = 0usize;
    while first < n && order[first] as usize == first {
        outer *= shape[first];
        first += 1;
    }
    let mut last = n;
    while last > first && order[last - 1] as usize == last - 1 {
        last -= 1;
        inner *= shape[last];
    }
    for &ax in &order[first..last] {
        active.push(ax as usize);
    }
    if active.is_empty() {
        return Some((outer, 1, 1, inner));
    }
    // Find split point where `active` is `[mid..last, first..mid]`.
    let mut split = 0usize;
    while split + 1 < active.len() && active[split + 1] == active[split] + 1 {
        split += 1;
    }
    let mid_len = split + 1;
    let tail_len = active.len() - mid_len;
    if tail_len == 0 {
        return None;
    }
    let d1_start = active[0];
    if d1_start != first + tail_len {
        return None;
    }
    for k in 0..tail_len {
        if active[mid_len + k] != first + k {
            return None;
        }
    }
    let d0: usize = shape[first..d1_start].iter().product();
    let d1: usize = shape[d1_start..last].iter().product();
    Some((outer, d0, d1, inner))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::View(view)) = &node.term else {
        return None;
    };
    let out_kind = elem_kind(node.form)?;
    let x = node.args[0];
    let xn = tree.node(x);
    if matches!(xn.term, Term::Op(Op::Append(_))) {
        return None;
    }
    let a_kind = elem_kind(xn.form)?;
    let out_len = tree.elements(at);
    if out_len == 0 {
        return None;
    }

    let (mode, name, reads, b_kind, outer, d0, d1, inner, src_w, dst_w, start_off, work_w) =
        match view {
            View::Slice { axis, start, .. } => {
                let ax = *axis as usize;
                if ax >= xn.shape.len() || ax >= node.shape.len() {
                    return None;
                }
                let off = tree.eval(start)? as usize;
                if off.checked_add(node.shape[ax])? > xn.shape[ax] {
                    return None;
                }
                let outer: usize = xn.shape[..ax].iter().product();
                let inner: usize = xn.shape[ax + 1..].iter().product();
                let src_w = xn.shape[ax] * inner;
                let dst_w = node.shape[ax] * inner;
                let start_off = off * inner;
                (
                    0,
                    "ax8860_slice",
                    vec![x],
                    a_kind,
                    outer,
                    1,
                    1,
                    1,
                    src_w,
                    dst_w,
                    start_off,
                    dst_w,
                )
            }
            View::Concat => {
                let y = *node.args.get(1)?;
                let yn = tree.node(y);
                if matches!(yn.term, Term::Op(Op::Append(_))) {
                    return None;
                }
                let bk = elem_kind(yn.form)?;
                if (a_kind == 2 || bk == 2 || out_kind == 2)
                    && !(a_kind == 2 && bk == 2 && out_kind == 2)
                {
                    return None;
                }
                let left = *xn.shape.last()?;
                let right = *yn.shape.last()?;
                let x_elems = tree.elements(x);
                if left == 0 || right == 0 || !x_elems.is_multiple_of(left) {
                    return None;
                }
                let outer = x_elems / left;
                if tree.elements(y) != outer.checked_mul(right)? {
                    return None;
                }
                (
                    1,
                    "ax8860_concat",
                    vec![x, y],
                    bk,
                    outer,
                    right,
                    1,
                    1,
                    left,
                    left + right,
                    0,
                    left.max(right),
                )
            }
            View::Expand { axis, .. } => {
                let ax = *axis as usize;
                if ax >= xn.shape.len() || ax >= node.shape.len() {
                    return None;
                }
                let outer: usize = xn.shape[..ax].iter().product();
                let inner: usize = xn.shape[ax + 1..].iter().product();
                let reps = node.shape[ax];
                (
                    2,
                    "ax8860_expand",
                    vec![x],
                    a_kind,
                    outer,
                    reps,
                    1,
                    inner,
                    1,
                    1,
                    0,
                    inner,
                )
            }
            View::Permute(order) => {
                let (outer, d0, d1, inner) = perm_blocks(&xn.shape, order)?;
                (
                    3,
                    "ax8860_permute",
                    vec![x],
                    a_kind,
                    outer,
                    d0,
                    d1,
                    inner,
                    1,
                    1,
                    0,
                    inner,
                )
            }
            View::Reshape(_) => return None,
        };
    if ((a_kind == 2 || out_kind == 2) && a_kind != out_kind)
        || outer == 0
        || d0 == 0
        || d1 == 0
        || inner == 0
        || src_w == 0
        || dst_w == 0
        || work_w == 0
    {
        return None;
    }

    let tune = ViewTune::at(&tree.knobs, plan_target(tree, outer));
    let par = if mode == 3 && outer < 4 { d1 } else { outer };
    let cores = pick_cores(par, tune.core_outer(), tune.max_cores());
    let params = [
        ("n_cores", cores),
        ("mode", mode),
        ("elem_a", a_kind),
        ("elem_b", b_kind),
        ("elem_out", out_kind),
        ("outer", outer),
        ("d0", d0),
        ("d1", d1),
        ("inner", inner),
        ("src_w", src_w),
        ("dst_w", dst_w),
        ("start_off", start_off),
    ];
    let max_w = tune.tile_w().min(work_w.next_multiple_of(INNER_STEP));
    let (text, _) = KERNEL.largest(tree, &params, "tile_w", max_w)?;

    let read_forms: Vec<_> = reads.iter().map(|&t| tree.node(t).form).collect();
    let read_bytes: Vec<_> = reads
        .iter()
        .map(|&t| tree.node(t).form.bytes(tree.elements(t)) as f64)
        .collect();
    let out_bytes = node.form.bytes(out_len) as f64;
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: read_bytes,
        trip: Ops {
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (out_bytes as usize).div_ceil(BEAT_BYTES * cores) as f64,
        group: 1,
        threads: cores,
        written: out_bytes,
        ..Load::default()
    };
    let kernel = AxKernel {
        name,
        text,
        sizes: vec![mode, outer, d0, d1, inner, dst_w],
        work: out_len,
        reads: read_forms,
        writes: vec![node.form],
        load,
    };
    Some(vec![Draft::new(kernel, reads, out_len)])
}

tessera_lower::rule!("ax8860_view", propose, lacks = LACKS);
