//! Adjacent-pair RoPE (`Pairs::Adjacent`) lowering rule for AX8860P.

use crate::kept::{axk_with_ids, fp32_flag, pick_cores, swap_words, turn_words};
use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS};
use tessera_graph::{Pairs, Stage};
use tessera_lower::{Draft, Load, Ops, T, Tree, plan_target, sites};

static KERNEL: Axk = axk_with_ids(include_str!("rope_adj.axk"));
const BEAT_BYTES: usize = 32;
const WIDTH_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_rope_adj" as RopeAdjTune;
    core_rows = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Stage = tree.site(at)?;
    let Stage::Rope {
        theta,
        pairs: Pairs::Adjacent,
        turned,
    } = site.stage
    else {
        return None;
    };
    let ((pos, batch), width) = (site.operand?, site.width);
    if tree.node(pos).form.name() != "u32"
        || batch == 0
        || width == 0
        || width > 128
        || !width.is_multiple_of(WIDTH_STEP)
        || !theta.is_finite()
        || theta <= 0.0
    {
        return None;
    }
    let denom = batch.checked_mul(width)?;
    if !site.len.is_multiple_of(denom) {
        return None;
    }
    let heads = site.len / denom;
    if heads == 0 {
        return None;
    }
    let (xf, of) = (tree.node(site.x).form, tree.node(at).form);
    let (fx, fo) = (fp32_flag(xf)?, fp32_flag(of)?);
    let tune = RopeAdjTune::at(&tree.knobs, plan_target(tree, batch));
    let cores = pick_cores(batch, tune.core_rows(), tune.max_cores());
    let turned = turned.map_or(width / 2, |t| t as usize);
    let params = [
        ("n_cores", cores),
        ("batch", batch),
        ("heads", heads),
        ("width", width),
        ("fp32_rows", fx),
        ("fp32_results", fo),
    ];
    let consts = [
        ("turn_words", Const::Words(turn_words(width, turned, theta))),
        ("swap_words", Const::Words(swap_words(width))),
    ];
    let (text, _) = KERNEL.largest_with(tree, &params, &consts, "row_tile", 1)?;
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![xf.bytes(site.len) as f64, (4 * batch) as f64],
        trip: Ops {
            float: 48.0,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (4 * site.len).div_ceil(BEAT_BYTES * cores) as f64,
        group: 1,
        threads: cores,
        written: of.bytes(site.len) as f64,
        ..Load::default()
    };
    let kernel = AxKernel {
        name: "ax8860_rope_adj",
        text,
        sizes: vec![batch, heads, width],
        work: site.len,
        reads: vec![xf, tree.node(pos).form],
        writes: vec![of],
        load,
    };
    Some(vec![Draft::new(kernel, [site.x, pos], site.len)])
}

tessera_lower::rule!("ax8860_rope_adj", propose, lacks = LACKS);
