//! Sparse ReLU MQA indexer (`Op::SparseIndex`) lowering rule for AX8860P.

use crate::kept::{KeptOut, SparseKernel, axk_with_ids, fp32_flag, pick_cores, resolve_comp};
use tessera_ax8860_axk::{Axk, LACKS};
use tessera_graph::Op;
use tessera_lower::form::{U32_FORM, plain};
use tessera_lower::{Draft, Load, Ops, Read, T, Term, Tree, plan_target};

static KERNEL: Axk = axk_with_ids(include_str!("sparse_index.axk"));
const PRODUCT_KEYS: usize = 128;
const BEAT_BYTES: usize = 32;
const DIM_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_sparse_index" as SparseIndexTune;
    products = 4, knob 1..=64;
    core_rows = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::SparseIndex(cfg)) = &node.term else {
        return None;
    };
    let (q, w, k_t) = (node.args[0], node.args[1], node.args[2]);
    let ratio = cfg.ratio as usize;
    let topk = cfg.topk as usize;
    let cand_topk = cfg.cand_topk as usize;
    if ratio == 0 || topk == 0 {
        return None;
    }
    let (seqs, batch, ctx, ih, id, k_read, dep, k_form) = if cfg.ragged {
        let &[rows, h, d] = &tree.node(q).shape[..] else {
            return None;
        };
        let &[s, _, _] = &tree.node(k_t).shape[..] else {
            return None;
        };
        let (k_ctx, kr, dep, kf) = resolve_comp(tree, k_t)?;
        (s, rows, k_ctx, h, d, kr, dep, kf)
    } else {
        let &[s, c, h, d] = &tree.node(q).shape[..] else {
            return None;
        };
        (
            s,
            c,
            c,
            h,
            d,
            Read::Node(k_t),
            None,
            plain(tree.node(k_t).form),
        )
    };
    if seqs == 0
        || batch == 0
        || ctx == 0
        || !ctx.is_multiple_of(ratio)
        || ih == 0
        || id == 0
        || !id.is_multiple_of(DIM_STEP)
    {
        return None;
    }
    let q_form = plain(tree.node(q).form);
    let w_form = plain(tree.node(w).form);
    let (fq, fw, fk) = (fp32_flag(q_form)?, fp32_flag(w_form)?, fp32_flag(k_form)?);
    let bs = cfg.block_size.max(1) as usize;
    let (cand, cand_stride, cand_off, cand_len) = if cfg.has_cand {
        let c = node.args[3];
        if tree.node(c).form.name() != "u32" {
            return None;
        }
        let stride = *tree.node(c).shape.last()?;
        let off = (cfg.cand_off as usize).min(stride);
        (Some(c), stride, off, stride.saturating_sub(off).max(1))
    } else {
        (None, 1, 0, 1)
    };
    let (sl, pos) = if cfg.ragged {
        let base = 3 + usize::from(cfg.has_cand);
        let [s, p] = [node.args[base], node.args[base + 1]];
        if tree.node(s).form.name() != "u32" || tree.node(p).form.name() != "u32" {
            return None;
        }
        (Some(s), Some(p))
    } else {
        (None, None)
    };
    let total_rows = if cfg.ragged { batch } else { seqs * batch };
    let tune = SparseIndexTune::at(&tree.knobs, plan_target(tree, total_rows));
    let cores = pick_cores(total_rows, tune.core_rows(), tune.max_cores());
    let params = [
        ("n_cores", cores),
        ("ragged", usize::from(cfg.ragged)),
        ("has_cand", usize::from(cfg.has_cand)),
        ("slots", seqs),
        ("batch", batch),
        ("ctx", ctx),
        ("ih", ih),
        ("id", id),
        ("ratio", ratio),
        ("topk", topk),
        ("cand_topk", cand_topk),
        ("bs", bs),
        ("cand_stride", cand_stride),
        ("cand_off", cand_off),
        ("cand_len", cand_len),
        ("fp32_q", fq),
        ("fp32_w", fw),
        ("fp32_k", fk),
    ];
    let max_cols = if cfg.has_cand {
        (cand_len * bs).max(1)
    } else {
        (ctx / ratio).max(1)
    };
    let max_prods = max_cols.div_ceil(PRODUCT_KEYS).min(tune.products()).max(1);
    let (text, _) = KERNEL.largest(tree, &params, "products", max_prods)?;

    let mut reads = vec![Read::Node(q), Read::Node(w), k_read];
    let mut read_forms = vec![q_form, w_form, k_form];
    if let Some(c) = cand {
        reads.push(Read::Node(c));
        read_forms.push(tree.node(c).form);
    }
    if let (Some(s), Some(p)) = (sl, pos) {
        reads.extend([Read::Node(s), Read::Node(p)]);
        read_forms.extend([tree.node(s).form, tree.node(p).form]);
    }
    let skip_tail = usize::from(dep.is_some());
    if let Some(d) = dep {
        reads.push(d);
        read_forms.push(tree.node(k_t).form);
    }
    let out_len = total_rows * (topk + cand_topk);
    let work = total_rows * max_cols * ih * id * 2;
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![
            q_form.bytes(total_rows * ih * id) as f64,
            k_form.bytes(total_rows * max_cols * id) as f64,
        ],
        trip: Ops {
            float: (2 * PRODUCT_KEYS * ih) as f64,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (total_rows * max_cols * ih).div_ceil(PRODUCT_KEYS * cores) as f64,
        group: 1,
        threads: cores,
        written: U32_FORM.bytes(out_len) as f64,
        ..Load::default()
    };
    let kernel = SparseKernel {
        name: "ax8860_sparse_index",
        text,
        sizes: vec![seqs, total_rows, max_cols, ih, id, topk],
        work,
        reads: read_forms,
        skip_tail,
        writes: vec![U32_FORM],
        kept_out: KeptOut::None,
        commit_text: None,
        load,
    };
    Some(vec![Draft::new(kernel, reads, out_len)])
}

tessera_lower::rule!("ax8860_sparse_index", propose, lacks = LACKS);
