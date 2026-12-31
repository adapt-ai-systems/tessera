//! General TENG FP32 matmul for small, unaligned, or batched products.

use crate::kept::{fp32_flag, pick_cores, tail_mask};
use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, is_bf16};
use tessera_graph::Op;
use tessera_lower::{Draft, Load, Ops, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::new(include_str!("gemm.axk"));
const BEAT_BYTES: usize = 32;
const K_STEP: usize = 16;
const CONV_STEP: usize = 16;
const CONV_MAX_ROWS: usize = 1 << 10;

tessera_lower::knob_table! {
    kernel "ax8860_gemm" as GemmTune;
    tile_n = 8, knob 1..=8;
    tile_k = 256, knob 16..=4096;
    core_rows = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, w) = (node.args[0], *node.args.get(1)?);
    let (xn, wn) = (tree.node(x), tree.node(w));
    if wn.shape.len() < 2 {
        return None;
    }
    let lead = wn.shape.len() - 2;
    let batches: usize = wn.shape[..lead].iter().product();
    let n = wn.shape[lead];
    let k = wn.shape[lead + 1];
    if n == 0 || k == 0 || batches == 0 {
        return None;
    }
    let x_elems = tree.elements(x);
    if !x_elems.is_multiple_of(k) {
        return None;
    }
    let m = x_elems / k;
    let rows = m.max(batches);
    if m == 0 || !rows.is_multiple_of(m) || !rows.is_multiple_of(batches) {
        return None;
    }
    let (x_div, w_div) = (rows / m, rows / batches);
    // Defer standard 2D BF16 leaf matmuls to `ax8860_matmul`.
    if tree.leaf(w)
        && wn.shape.len() == 2
        && is_bf16(wn.form) == Some(true)
        && n.is_multiple_of(CONV_STEP)
        && k.is_multiple_of(CONV_STEP)
        && m <= CONV_MAX_ROWS
    {
        return None;
    }
    let (fx, fw, fo) = (
        fp32_flag(xn.form)?,
        fp32_flag(wn.form)?,
        fp32_flag(node.form)?,
    );
    let tune = GemmTune::at(&tree.knobs, plan_target(tree, rows));
    let cores = pick_cores(rows, tune.core_rows(), tune.max_cores());
    let tile_n = tune.tile_n().min(n).max(1);
    let max_k = tune.tile_k().min(k.next_multiple_of(K_STEP));
    let mut tile_k = max_k.next_multiple_of(K_STEP);
    let (text, tile_n) = loop {
        let params = [
            ("n_cores", cores),
            ("rows", rows),
            ("m", m),
            ("batches", batches),
            ("n", n),
            ("k", k),
            ("x_div", x_div),
            ("w_div", w_div),
            ("fp32_x", fx),
            ("fp32_w", fw),
            ("fp32_out", fo),
            ("tile_k", tile_k),
        ];
        let consts = [("tail_mask", Const::Words(tail_mask(k, tile_k)))];
        if let Some(hit) = KERNEL.largest_with(tree, &params, &consts, "tile_n", tile_n) {
            break hit;
        }
        if tile_k <= K_STEP {
            return None;
        }
        tile_k = (tile_k / 2).next_multiple_of(K_STEP);
    };

    let out_len = rows * n;
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![
            xn.form.bytes(m * k) as f64,
            wn.form.bytes(batches * n * k) as f64,
        ],
        trip: Ops {
            float: 16.0,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (rows * n * k).div_ceil(8 * cores) as f64,
        group: 1,
        threads: cores,
        written: node.form.bytes(out_len) as f64,
        ..Load::default()
    };
    let kernel = AxKernel {
        name: "ax8860_gemm",
        text,
        sizes: vec![rows, batches, n, k, tile_n, tile_k],
        work: rows * n * k,
        reads: vec![xn.form, wn.form],
        writes: vec![node.form],
        load,
    };
    Some(vec![Draft::new(kernel, [x, w], out_len)])
}

tessera_lower::rule!("ax8860_gemm", propose, lacks = LACKS);
