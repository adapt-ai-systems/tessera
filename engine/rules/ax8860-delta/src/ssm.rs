//! Selective state-space (`Op::Ssm`) lowering rule for AX8860P.

use crate::kept::{StateKernel, fp32_flag, pick_cores};
use tessera_ax8860_axk::{Axk, LACKS};
use tessera_lower::form::F32_FORM;
use tessera_lower::sites::Ssm;
use tessera_lower::{Draft, Keeping, Load, Ops, Read, T, Tree, plan_target};

static KERNEL: Axk = Axk::including(
    include_str!("ssm.axk"),
    &[("ids.axk", include_str!("ids.axk"))],
);
const BEAT_BYTES: usize = 32;
const HD_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_ssm" as SsmTune;
    tile_hd = 64, knob 16..=1024;
    row_tile = 16, knob 1..=1024;
    seg_slots = 4, knob 1..=1024;
    core_heads = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

fn compile_ssm(
    tree: &Tree,
    base: &[(&'static str, usize)],
    max_hd: usize,
    max_rows: usize,
    max_slots: usize,
) -> Option<(&'static str, usize, usize, usize)> {
    let mut ss = max_slots.max(1);
    loop {
        let mut rt = max_rows.max(1);
        loop {
            let mut p = base.to_vec();
            p.extend([("row_tile", rt), ("seg_slots", ss)]);
            if let Some((text, hd)) = KERNEL.largest(tree, &p, "tile_hd", max_hd) {
                return Some((text, hd, rt, ss));
            }
            if rt == 1 {
                break;
            }
            rt /= 2;
        }
        if ss == 1 {
            break;
        }
        ss /= 2;
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let s: Ssm = tree.site(at)?;
    let node = tree.node(at);
    let batch = s.rows.most();
    if s.seqs == 0
        || batch == 0
        || s.heads == 0
        || s.groups == 0
        || s.state_dim == 0
        || s.head_dim == 0
        || !s.heads.is_multiple_of(s.groups)
    {
        return None;
    }
    let [x, b, c, dec, dt] = s.reads;
    let [fx, fb, fc, fdec, fdt, fo] = [x, b, c, dec, dt, at]
        .map(|t| fp32_flag(tree.node(t).form))
        .into_iter()
        .collect::<Option<Vec<_>>>()?
        .try_into()
        .ok()?;

    if let Some((_, [sl, pos])) = s.state
        && (tree.node(sl).form.name() != "u32" || tree.node(pos).form.name() != "u32")
    {
        return None;
    }
    let ragged = s.state.is_some();
    let fast_decode = ragged && batch == s.seqs;
    let keeping = s.state.map(|_| tree.keeping());
    let copy_state = usize::from(keeping == Some(Keeping::Peeks));
    let tune = SsmTune::at(&tree.knobs, plan_target(tree, batch));
    let cores = pick_cores(s.heads, tune.core_heads(), tune.max_cores());
    let max_hd = tune.tile_hd().min(s.head_dim.next_multiple_of(HD_STEP));
    let max_rows = if fast_decode {
        1
    } else {
        tune.row_tile().min(batch)
    };
    let max_slots = if fast_decode {
        tune.seg_slots().min(s.seqs)
    } else {
        1
    };
    let base_params = [
        ("n_cores", cores),
        ("ragged", usize::from(ragged)),
        ("fast_decode", usize::from(fast_decode)),
        ("slots", s.seqs),
        ("batch", batch),
        ("heads", s.heads),
        ("groups", s.groups),
        ("ns", s.state_dim),
        ("hd", s.head_dim),
        ("fp32_x", fx),
        ("fp32_b", fb),
        ("fp32_c", fc),
        ("fp32_dec", fdec),
        ("fp32_dt", fdt),
        ("fp32_out", fo),
    ];
    let mut p0 = base_params.to_vec();
    p0.push(("copy_state", copy_state));
    let (text, tile_hd, row_tile, seg_slots) = compile_ssm(tree, &p0, max_hd, max_rows, max_slots)?;
    let (commit_text, mut reads, mut read_forms, mut writes) = match s.state {
        Some((idx, [sl, pos])) => {
            let ct = if keeping == Some(Keeping::Peeks) {
                let mut pc = base_params.to_vec();
                pc.extend([
                    ("copy_state", 0),
                    ("row_tile", row_tile),
                    ("seg_slots", seg_slots),
                ]);
                Some(KERNEL.largest(tree, &pc, "tile_hd", tile_hd)?.0)
            } else {
                None
            };
            let mut rds = vec![
                Read::Node(x),
                Read::Node(b),
                Read::Node(c),
                Read::Node(dec),
                Read::Node(dt),
            ];
            let mut rf: Vec<_> = [x, b, c, dec, dt]
                .iter()
                .map(|&t| tree.node(t).form)
                .collect();
            if !fast_decode {
                rds.push(Read::Node(sl));
                rf.push(tree.node(sl).form);
            }
            rds.extend([Read::Node(pos), Read::Kept(idx)]);
            rf.extend([tree.node(pos).form, F32_FORM]);
            (ct, rds, rf, vec![node.form, F32_FORM])
        }
        None => {
            let rds: Vec<_> = [x, b, c, dec, dt].into_iter().map(Read::Node).collect();
            let rf: Vec<_> = [x, b, c, dec, dt]
                .iter()
                .map(|&t| tree.node(t).form)
                .collect();
            (None, rds, rf, vec![node.form])
        }
    };
    let total_rows = if ragged { batch } else { s.seqs * batch };
    let out_len = total_rows * s.heads * s.head_dim;
    let state_bytes = if ragged {
        F32_FORM.bytes(s.seqs * s.heads * s.state_dim * s.head_dim) as f64
    } else {
        0.0
    };
    let mut read_bytes: Vec<f64> = s
        .reads
        .iter()
        .map(|&t| tree.node(t).form.bytes(tree.elements(t)) as f64)
        .collect();
    if ragged {
        read_bytes.extend([(4 * batch) as f64, (4 * batch) as f64, state_bytes]);
    }
    let work = out_len * s.state_dim * 4;
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: read_bytes,
        trip: Ops {
            float: 32.0,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (work / 32).div_ceil(cores) as f64,
        group: 1,
        threads: cores,
        written: node.form.bytes(out_len) as f64 + state_bytes,
        ..Load::default()
    };
    let kernel = StateKernel {
        name: "ax8860_ssm",
        text,
        sizes: vec![total_rows, s.heads, s.state_dim, s.head_dim, tile_hd],
        work,
        reads: std::mem::take(&mut read_forms),
        writes: std::mem::take(&mut writes),
        keeping,
        commit_text,
        load,
    };
    Some(vec![Draft::new(
        kernel,
        std::mem::take(&mut reads),
        out_len,
    )])
}

tessera_lower::rule!("ax8860_ssm", propose, lacks = LACKS);
