//! Extra AX8860P row, select, and cast lowering rules.

use crate::kept::{axk_with_ids, fp32_flag, pick_cores, tail_mask};
use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, is_bf16};
use tessera_graph::{Act, Op, Select, Stage};
use tessera_lower::{Draft, Load, Ops, T, Term, Tree, plan_target, sites};

static KERNEL: Axk = axk_with_ids(include_str!("extra_row.axk"));
const BEAT_BYTES: usize = 32;
const W_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_extra_row" as ExtraRowTune;
    tile_w = 512, knob 16..=4096;
    core_rows = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

fn bits(v: f32) -> i32 {
    v.to_bits().cast_signed()
}

fn seq_words(n: usize, start: usize) -> Vec<i32> {
    (0..n).map(|i| bits((start + i) as f32)).collect()
}

struct Spec {
    mode: usize,
    name: &'static str,
    rows: usize,
    width: usize,
    picks: usize,
    table_rows: usize,
    weighted: usize,
    fx: usize,
    fw: usize,
    fo: usize,
    sub_op: usize,
    rhs_span: usize,
    reads: Vec<T>,
    out_len: usize,
    param: f32,
    first: usize,
    fallback: bool,
}

fn elem_spec(tree: &Tree, at: T, stage: &Stage) -> Option<Spec> {
    let node = tree.node(at);
    let x = node.args[0];
    let len = tree.elements(at);
    let (sub_op, param, name, has_rhs) = match *stage {
        Stage::Add => (0, 0.0, "ax8860_elem_add", true),
        Stage::Mul => (1, 0.0, "ax8860_elem_mul", true),
        Stage::Scale(by) => (2, by, "ax8860_elem_scale", false),
        Stage::Shift(by) => (3, by, "ax8860_elem_shift", false),
        Stage::Min(hi) => (4, hi, "ax8860_elem_min", false),
        Stage::Max(lo) => (5, lo, "ax8860_elem_max", false),
        Stage::Act(Act::Sigmoid) => (6, 0.0, "ax8860_elem_sigmoid", false),
        Stage::Act(Act::Silu) => (7, 0.0, "ax8860_elem_silu", false),
        Stage::Act(Act::Exp) => (8, 0.0, "ax8860_elem_exp", false),
        Stage::Act(Act::Relu) => (9, 0.0, "ax8860_elem_relu", false),
        _ => return None,
    };
    let mut reads = vec![x];
    let (width, rhs_span, fw) = if has_rhs {
        let y = *node.args.get(1)?;
        let y_len = tree.elements(y);
        let fw = fp32_flag(tree.node(y).form)?;
        reads.push(y);
        if y_len == 0 {
            return None;
        } else if y_len == len {
            (*node.shape.last()?, 1, fw)
        } else if y_len == 1 {
            (*node.shape.last()?, 3, fw)
        } else if len.is_multiple_of(y_len) {
            (y_len, 2, fw)
        } else {
            return None;
        }
    } else {
        (*node.shape.last()?, 0, 1)
    };
    if width == 0 || !len.is_multiple_of(width) {
        return None;
    }
    let rows = len / width;
    Some(Spec {
        mode: 7,
        name,
        rows,
        width,
        picks: 1,
        table_rows: 1,
        weighted: 0,
        fx: fp32_flag(tree.node(x).form)?,
        fw,
        fo: fp32_flag(node.form)?,
        sub_op,
        rhs_span,
        reads,
        out_len: len,
        param,
        first: 0,
        fallback: true,
    })
}

fn match_spec(tree: &Tree, at: T) -> Option<Spec> {
    let node = tree.node(at);
    match &node.term {
        Term::Stage(Stage::Act(Act::Softplus | Act::SignedSqrt)) => {
            let x = node.args[0];
            let width = *node.shape.last()?;
            let len = tree.elements(at);
            let rows = len.checked_div(width)?;
            let mode = usize::from(node.term == Term::Stage(Stage::Act(Act::SignedSqrt)));
            Some(Spec {
                mode,
                name: if mode == 0 {
                    "ax8860_softplus"
                } else {
                    "ax8860_signed_sqrt"
                },
                rows,
                width,
                picks: 1,
                table_rows: 1,
                weighted: 0,
                fx: fp32_flag(tree.node(x).form)?,
                fw: 1,
                fo: fp32_flag(node.form)?,
                sub_op: 0,
                rhs_span: 0,
                reads: vec![x],
                out_len: len,
                param: 0.0,
                first: 0,
                fallback: false,
            })
        }
        Term::Stage(Stage::UnitSum) => {
            let x = node.args[0];
            let width = *node.shape.last()?;
            let len = tree.elements(at);
            let rows = len.checked_div(width)?;
            Some(Spec {
                mode: 2,
                name: "ax8860_unit_sum",
                rows,
                width,
                picks: 1,
                table_rows: 1,
                weighted: 0,
                fx: fp32_flag(tree.node(x).form)?,
                fw: 1,
                fo: fp32_flag(node.form)?,
                sub_op: 0,
                rhs_span: 0,
                reads: vec![x],
                out_len: len,
                param: 0.0,
                first: 0,
                fallback: false,
            })
        }
        Term::Stage(Stage::Rms { .. } | Stage::RmsNorm { .. }) => {
            let site: sites::Stage = tree.site(at)?;
            let (eps, weighted) = site.rms()?;
            if site.width == 0 || site.width.is_multiple_of(W_STEP) {
                return None;
            }
            let rows = site.len.checked_div(site.width)?;
            let mut reads = vec![site.x];
            let fw = match site.operand {
                Some((w, n)) if n == site.width => {
                    reads.push(w);
                    fp32_flag(tree.node(w).form)?
                }
                Some(_) => return None,
                None => 1,
            };
            Some(Spec {
                mode: 3,
                name: "ax8860_rms_small",
                rows,
                width: site.width,
                picks: 1,
                table_rows: 1,
                weighted: usize::from(weighted),
                fx: fp32_flag(tree.node(site.x).form)?,
                fw,
                fo: fp32_flag(node.form)?,
                sub_op: 0,
                rhs_span: 0,
                reads,
                out_len: site.len,
                param: eps,
                first: 0,
                fallback: false,
            })
        }
        Term::Stage(Stage::Center) => {
            let x = node.args[0];
            let width = *node.shape.last()?;
            let len = tree.elements(at);
            let rows = len.checked_div(width)?;
            Some(Spec {
                mode: 9,
                name: "ax8860_center",
                rows,
                width,
                picks: 1,
                table_rows: 1,
                weighted: 0,
                fx: fp32_flag(tree.node(x).form)?,
                fw: 1,
                fo: fp32_flag(node.form)?,
                sub_op: 0,
                rhs_span: 0,
                reads: vec![x],
                out_len: len,
                param: 0.0,
                first: 0,
                fallback: false,
            })
        }
        Term::Stage(Stage::Causal) => {
            let (x, ids) = (node.args[0], node.args[1]);
            if tree.node(ids).form.name() != "u32" {
                return None;
            }
            let width = *node.shape.last()?;
            let len = tree.elements(at);
            let rows = len.checked_div(width)?;
            let ids_len = tree.elements(ids);
            if ids_len == 0 || !rows.is_multiple_of(ids_len) {
                return None;
            }
            Some(Spec {
                mode: 8,
                name: "ax8860_causal",
                rows,
                width,
                picks: 1,
                table_rows: ids_len,
                weighted: 0,
                fx: fp32_flag(tree.node(x).form)?,
                fw: 1,
                fo: fp32_flag(node.form)?,
                sub_op: 0,
                rhs_span: 0,
                reads: vec![x, ids],
                out_len: len,
                param: -1e30,
                first: 0,
                fallback: false,
            })
        }
        Term::Stage(stage) => elem_spec(tree, at, stage),
        Term::Op(Op::Select(Select::Take)) => {
            let (x, ids) = (node.args[0], node.args[1]);
            if tree.node(ids).form.name() != "u32" {
                return None;
            }
            let width = *tree.node(x).shape.last()?;
            let x_len = tree.elements(x);
            if width == 0 || !x_len.is_multiple_of(width) {
                return None;
            }
            let rows = x_len / width;
            let out_len = tree.elements(ids);
            if rows == 0 || !out_len.is_multiple_of(rows) {
                return None;
            }
            let picks = out_len / rows;
            if picks == 0 {
                return None;
            }
            let (first, _) = tree.row_share(x);
            Some(Spec {
                mode: 4,
                name: "ax8860_take",
                rows,
                width,
                picks,
                table_rows: 1,
                weighted: 0,
                fx: fp32_flag(tree.node(x).form)?,
                fw: 1,
                fo: fp32_flag(node.form)?,
                sub_op: 0,
                rhs_span: 0,
                reads: vec![x, ids],
                out_len,
                param: 0.0,
                first,
                fallback: false,
            })
        }
        Term::Op(Op::Select(Select::Gather)) => {
            let (table, ids) = (node.args[0], node.args[1]);
            if matches!(tree.node(table).term, Term::Op(Op::Append(_)))
                || tree.share(table).is_some()
                || tree.node(ids).form.name() != "u32"
            {
                return None;
            }
            let table_rows = *tree.node(table).shape.first()?;
            let rows = tree.elements(ids);
            let t_len = tree.elements(table);
            if table_rows == 0 || !t_len.is_multiple_of(table_rows) {
                return None;
            }
            let width = t_len / table_rows;
            let tf = tree.node(table).form;
            if tf.bytes(width).is_multiple_of(BEAT_BYTES) {
                return None;
            }
            Some(Spec {
                mode: 5,
                name: "ax8860_gather_small",
                rows,
                width,
                picks: 1,
                table_rows,
                weighted: 0,
                fx: fp32_flag(tf)?,
                fw: 1,
                fo: fp32_flag(node.form)?,
                sub_op: 0,
                rhs_span: 0,
                reads: vec![table, ids],
                out_len: rows * width,
                param: 0.0,
                first: 0,
                fallback: false,
            })
        }
        Term::Op(Op::Cast(_)) => {
            let x = node.args[0];
            let (xf, of) = (tree.node(x).form, node.form);
            let (sub_op, fx, fo) = match (xf.name() == "u32", of.name() == "u32") {
                (true, false) => (0, 1, usize::from(!is_bf16(of)?)),
                (false, true) => (1, usize::from(!is_bf16(xf)?), 1),
                (false, false) => (2, usize::from(!is_bf16(xf)?), usize::from(!is_bf16(of)?)),
                (true, true) => return None,
            };
            let len = tree.elements(at);
            let width = *node.shape.last()?;
            let rows = len.checked_div(width)?;
            Some(Spec {
                mode: 6,
                name: "ax8860_cast",
                rows,
                width,
                picks: 1,
                table_rows: 1,
                weighted: 0,
                fx,
                fw: 1,
                fo,
                sub_op,
                rhs_span: 0,
                reads: vec![x],
                out_len: len,
                param: 0.0,
                first: 0,
                fallback: false,
            })
        }
        _ => None,
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let sp = match_spec(tree, at)?;
    if sp.rows == 0 || sp.width == 0 || sp.out_len == 0 || !sp.param.is_finite() {
        return None;
    }
    let tune = ExtraRowTune::at(&tree.knobs, plan_target(tree, sp.rows));
    let cores = pick_cores(sp.rows, tune.core_rows(), tune.max_cores());
    let max_w = if matches!(sp.mode, 2 | 3 | 5 | 9) {
        sp.width.next_multiple_of(W_STEP)
    } else {
        tune.tile_w()
            .min(sp.width.next_multiple_of(W_STEP))
            .next_multiple_of(W_STEP)
    };
    let mut tile_w = max_w;
    let text = loop {
        let params = [
            ("n_cores", cores),
            ("mode", sp.mode),
            ("rows", sp.rows),
            ("width", sp.width),
            ("picks", sp.picks),
            ("table_rows", sp.table_rows),
            ("weighted", sp.weighted),
            ("fp32_x", sp.fx),
            ("fp32_w", sp.fw),
            ("fp32_out", sp.fo),
            ("sub_op", sp.sub_op),
            ("rhs_span", sp.rhs_span),
            ("tile_w", tile_w),
        ];
        let consts = [
            ("tail_mask", Const::Words(tail_mask(sp.width, tile_w))),
            ("inv_width", Const::Value(1.0 / sp.width as f32)),
            ("param_word", Const::Words(vec![bits(sp.param)])),
            ("sqrt_floor_word", Const::Words(vec![bits(1e-6)])),
            ("tiny_word", Const::Words(vec![bits(f32::MIN_POSITIVE)])),
            ("tile_step", Const::Value(tile_w as f32)),
            (
                "col_idx",
                Const::Words(seq_words(
                    if matches!(sp.mode, 4 | 8) {
                        tile_w
                    } else {
                        W_STEP
                    },
                    sp.first,
                )),
            ),
            (
                "tr_idx",
                Const::Words(seq_words(if sp.mode == 5 { sp.table_rows } else { 1 }, 0)),
            ),
        ];
        if let Some((t, _)) = KERNEL.largest_with(tree, &params, &consts, "row_tile", 1) {
            break t;
        }
        if matches!(sp.mode, 2 | 3 | 5 | 9) || tile_w <= W_STEP {
            return None;
        }
        tile_w = (tile_w / 2).next_multiple_of(W_STEP);
    };

    let read_forms: Vec<_> = sp.reads.iter().map(|&t| tree.node(t).form).collect();
    let read_bytes: Vec<_> = sp
        .reads
        .iter()
        .map(|&t| tree.node(t).form.bytes(tree.elements(t)) as f64)
        .collect();
    let out_form = tree.node(at).form;
    let penalty = if sp.fallback { 8.0 } else { 1.0 };
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: read_bytes,
        trip: Ops {
            float: 16.0 * penalty,
            loads: penalty,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (sp.rows * sp.width).div_ceil(8 * cores) as f64,
        group: 1,
        threads: cores,
        written: out_form.bytes(sp.out_len) as f64,
        ..Load::default()
    };
    let kernel = AxKernel {
        name: sp.name,
        text,
        sizes: vec![sp.mode, sp.rows, sp.width, sp.picks],
        work: sp.out_len.max(sp.rows * sp.width),
        reads: read_forms,
        writes: vec![out_form],
        load,
    };
    Some(vec![Draft::new(kernel, sp.reads, sp.out_len)])
}

tessera_lower::rule!("ax8860_extra_row", propose, lacks = LACKS);
