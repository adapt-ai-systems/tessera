//! Gated DeltaNet lowering rule for AX8860P.

use crate::kept::{StateKernel, fp32_flag, pick_cores};
use tessera_ax8860_axk::{Axk, Const, LACKS};
use tessera_graph::Op;
use tessera_lower::form::F32_FORM;
use tessera_lower::sites::Delta;
use tessera_lower::{Draft, Keeping, Load, Ops, Read, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(
    include_str!("delta.axk"),
    &[("ids.axk", include_str!("ids.axk"))],
);
static FAST: Axk = Axk::including(
    include_str!("delta_fast.axk"),
    &[("ids.axk", include_str!("ids.axk"))],
);
const BEAT_BYTES: usize = 32;
const DV_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_delta" as DeltaTune;
    tile_dv = 128, knob 16..=1024;
    row_tile = 16, knob 1..=1024;
    h_bufs = 4, knob 1..=4;
    seg_slots = 2, knob 1..=1024;
    seg_heads = 32, knob 1..=1024;
    chunk_t = 64, knob 16..=128;
    core_heads = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

fn snap_bufs(v: usize) -> usize {
    if v >= 4 {
        4
    } else if v >= 2 {
        2
    } else {
        1
    }
}

fn compile_delta(
    tree: &Tree,
    params: &[(&'static str, usize)],
    consts: &[(&'static str, Const)],
    tile_dv: usize,
    row_tile: usize,
) -> Option<&'static str> {
    let mut dv = tile_dv.next_multiple_of(DV_STEP);
    while dv >= DV_STEP {
        let mut p = params.to_vec();
        p.push(("tile_dv", dv));
        if let Some((text, _)) = KERNEL.largest_with(tree, &p, consts, "row_tile", row_tile) {
            return Some(text);
        }
        dv = (dv / 2 / DV_STEP) * DV_STEP;
    }
    None
}

fn compile_wy(
    tree: &Tree,
    params: &[(&'static str, usize)],
    consts: &[(&'static str, Const)],
    batch: usize,
    max_chunk: usize,
) -> Option<&'static str> {
    for c in [64usize, 32, 16] {
        if c <= max_chunk && batch.is_multiple_of(c) {
            let mut p = params.to_vec();
            p.extend([
                ("tile_dv", 128),
                ("h_bufs", 4),
                ("seg_heads", 16),
                ("chunk_t", c),
            ]);
            if let Some((text, _)) = FAST.largest_with(tree, &p, consts, "seg_slots", 1) {
                return Some(text);
            }
        }
    }
    None
}

fn compile_decode_fast(
    tree: &Tree,
    params: &[(&'static str, usize)],
    consts: &[(&'static str, Const)],
    tune: &DeltaTune,
    slots: usize,
    heads: usize,
) -> Option<&'static str> {
    let tdv_list: &[usize] = if tune.tile_dv() >= 128 {
        &[128, 64]
    } else {
        &[64]
    };
    let hb_start = snap_bufs(tune.h_bufs());
    let mut hb = hb_start;
    while hb >= 1 {
        for &tdv in tdv_list {
            let mut sh = tune.seg_heads().min(heads).max(1);
            while sh >= 1 {
                let mut p = params.to_vec();
                p.extend([
                    ("tile_dv", tdv),
                    ("h_bufs", hb),
                    ("seg_heads", sh),
                    ("chunk_t", 16),
                ]);
                if let Some((text, _)) =
                    FAST.largest_with(tree, &p, consts, "seg_slots", tune.seg_slots().min(slots))
                {
                    return Some(text);
                }
                if sh == 1 {
                    break;
                }
                sh /= 2;
            }
        }
        if hb == 1 {
            break;
        }
        hb /= 2;
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Delta(cfg)) = &node.term else {
        return None;
    };
    if cfg.tree {
        return None;
    }
    let site: Delta = tree.site(at)?;
    let batch = site.rows.most();
    if site.seqs == 0
        || batch == 0
        || site.heads == 0
        || site.kv_heads == 0
        || site.key_width == 0
        || site.width == 0
        || site.householder == 0
        || !site.heads.is_multiple_of(site.kv_heads)
        || !site.scale.is_finite()
    {
        return None;
    }
    let [q, k, v, g, b] = site.reads;
    let forms = [q, k, v, g, b].map(|t| tree.node(t).form);
    let flags = [
        fp32_flag(forms[0])?,
        fp32_flag(forms[1])?,
        fp32_flag(forms[2])?,
        fp32_flag(forms[3])?,
        fp32_flag(forms[4])?,
        fp32_flag(node.form)?,
    ];
    if let Some((_, [sl, pos])) = site.state
        && (tree.node(sl).form.name() != "u32" || tree.node(pos).form.name() != "u32")
    {
        return None;
    }
    let tune = DeltaTune::at(&tree.knobs, plan_target(tree, batch));
    let ragged = site.state.is_some();
    let keeping = site.state.map(|_| tree.keeping());
    let copy_state = usize::from(keeping == Some(Keeping::Peeks));
    let consts = [("scale", Const::Value(site.scale))];

    let wy_ok = !site.vector_decay
        && site.householder == 1
        && site.key_width == 128
        && site.width == 128
        && batch >= 16
        && (!ragged || site.seqs == 1);
    let dec_fast_ok = ragged && batch == site.seqs;
    let head_cores = pick_cores(site.heads, tune.core_heads(), tune.max_cores());
    let dec_cores = if site.seqs >= 4 && tune.max_cores() >= 4 && site.seqs.is_multiple_of(4) {
        4
    } else {
        head_cores
    };

    let fast_hit = if wy_ok {
        let p = [
            ("n_cores", head_cores),
            ("prefill", 1),
            ("has_state", usize::from(ragged)),
            ("slots", site.seqs),
            ("batch", batch),
            ("heads", site.heads),
            ("kv_heads", site.kv_heads),
            ("dk", site.key_width),
            ("dv", site.width),
            ("hh", site.householder),
            ("vec_decay", 0),
            ("fp32_q", flags[0]),
            ("fp32_k", flags[1]),
            ("fp32_v", flags[2]),
            ("fp32_g", flags[3]),
            ("fp32_b", flags[4]),
            ("fp32_out", flags[5]),
        ];
        compile_wy(tree, &p, &consts, batch, tune.chunk_t()).map(|t| (t, head_cores))
    } else if dec_fast_ok {
        let p = [
            ("n_cores", dec_cores),
            ("prefill", 0),
            ("has_state", 1),
            ("slots", site.seqs),
            ("batch", batch),
            ("heads", site.heads),
            ("kv_heads", site.kv_heads),
            ("dk", site.key_width),
            ("dv", site.width),
            ("hh", site.householder),
            ("vec_decay", usize::from(site.vector_decay)),
            ("fp32_q", flags[0]),
            ("fp32_k", flags[1]),
            ("fp32_v", flags[2]),
            ("fp32_g", flags[3]),
            ("fp32_b", flags[4]),
            ("fp32_out", flags[5]),
        ];
        compile_decode_fast(tree, &p, &consts, &tune, site.seqs, site.heads).map(|t| (t, dec_cores))
    } else {
        None
    };

    let (use_fast, cores, text, commit_text) = if let Some((ft, fc)) = fast_hit {
        let ct = (keeping == Some(Keeping::Peeks)).then_some(ft);
        (true, fc, ft, ct)
    } else {
        let base = [
            ("n_cores", head_cores),
            ("ragged", usize::from(ragged)),
            ("slots", site.seqs),
            ("batch", batch),
            ("heads", site.heads),
            ("kv_heads", site.kv_heads),
            ("dk", site.key_width),
            ("dv", site.width),
            ("hh", site.householder),
            ("vec_decay", usize::from(site.vector_decay)),
            ("fp32_q", flags[0]),
            ("fp32_k", flags[1]),
            ("fp32_v", flags[2]),
            ("fp32_g", flags[3]),
            ("fp32_b", flags[4]),
            ("fp32_out", flags[5]),
            ("copy_state", copy_state),
        ];
        let tile_dv = tune.tile_dv().min(site.width.next_multiple_of(DV_STEP));
        let row_tile = tune.row_tile().min(batch);
        let text = compile_delta(tree, &base, &consts, tile_dv, row_tile)?;
        let ct = if keeping == Some(Keeping::Peeks) {
            let mut commit_p = base;
            commit_p[16].1 = 0;
            Some(compile_delta(tree, &commit_p, &consts, tile_dv, row_tile)?)
        } else {
            None
        };
        (false, head_cores, text, ct)
    };

    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    let mut read_forms = forms.to_vec();
    if let Some((idx, [sl, pos])) = site.state {
        if use_fast {
            reads.extend([Read::Node(pos), Read::Kept(idx)]);
            read_forms.extend([tree.node(pos).form, F32_FORM]);
        } else {
            reads.extend([Read::Node(sl), Read::Node(pos), Read::Kept(idx)]);
            read_forms.extend([tree.node(sl).form, tree.node(pos).form, F32_FORM]);
        }
    }
    let out_len = site.out();
    let rows_total = if ragged { batch } else { site.seqs * batch };
    let state_bytes = if ragged {
        F32_FORM.bytes(site.seqs * site.heads * site.key_width * site.width)
    } else {
        0
    };
    let work = rows_total * site.heads * site.key_width * site.width * (2 + 4 * site.householder);
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![
            forms[0].bytes(tree.elements(q)) as f64,
            forms[1].bytes(tree.elements(k)) as f64,
            forms[2].bytes(tree.elements(v)) as f64,
            state_bytes as f64,
        ],
        trip: Ops {
            float: (6 * site.householder * 8) as f64,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: work.div_ceil(8 * cores) as f64,
        group: 1,
        threads: cores,
        written: (node.form.bytes(out_len) + state_bytes) as f64,
        ..Load::default()
    };
    let writes = if ragged {
        vec![node.form, F32_FORM]
    } else {
        vec![node.form]
    };
    let kernel = StateKernel {
        name: "ax8860_delta",
        text,
        sizes: vec![site.seqs, batch, site.heads, site.key_width, site.width],
        work,
        reads: read_forms,
        writes,
        keeping,
        commit_text,
        load,
    };
    Some(vec![Draft::new(kernel, reads, out_len)])
}

tessera_lower::rule!("ax8860_delta", propose, lacks = LACKS);
