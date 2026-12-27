//! KDA composite lowering tests for GLM-5.3-Flash.

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Parts};
use tessera_graph_passes::shard;
use tessera_models::glm53f::{Config, Plain, Rotated, program, stepper};
use tessera_parity::{fused, fused_mxfp8, fused_rank, kda_gates_lower};
use tessera_trace::Graph;

const AB_KERNELS: &[&str] = &["cuda_kda_bfa", "cuda_kda_decay"];
const DECAY_KERNELS: &[&str] = &["cuda_kda_decay"];

fn lowering_config() -> Config {
    let mut c = Config::glm53f_small();
    c.stack.hidden = 128;
    c.stack.ffn = 128;
    c.dense_ffn = 128;
    c.stack.max_context = 64;
    c.kda.heads = 4;
    c.kda.head_dim = 32;
    c
}

fn check_rank(g: &Graph, sizes: &[(tessera_trace::DimName, u64)], rule: &str, want: &[&str]) {
    for rank in [0, 1] {
        let (kernels, declined) = fused_rank(g, sizes, rule, 2, rank);
        assert_eq!(kernels, want, "rank={rank}");
        assert!(declined.is_empty(), "rank={rank}");
    }
}

fn check_mxfp8(g: &Graph, layers: usize) {
    for rows in [1, 8, 16] {
        let sizes = [(Seqs, 1), (Rows, rows), (Context, 64)];
        assert_eq!(fused_mxfp8(g, &sizes, "cuda_kda_ab"), (2 * layers, vec![]));
    }
    let sizes = [(Seqs, 1), (Rows, 32), (Context, 64)];
    assert_eq!(fused_mxfp8(g, &sizes, "cuda_kda_decay"), (layers, vec![]));
}

#[test]
fn kda_stepper() {
    let c = lowering_config();
    let layers = c.kda_count() as usize;
    for g in [stepper::<Plain>(&c), stepper::<Rotated>(&c)] {
        kda_gates_lower(&g, &[1, 8, 16], &[32], 2 * layers, layers);
        check_mxfp8(&g, layers);
    }
}

#[test]
fn kda_program() {
    let c = lowering_config();
    let g = program::<Plain>(&c);
    let layers = c.kda_count() as usize;
    for (seqs, context) in [(1, 1), (1, 8), (2, 4), (2, 8)] {
        let sizes = [(Seqs, seqs), (Context, context)];
        assert_eq!(fused(&g, &sizes, "cuda_kda_ab"), (2 * layers, vec![]));
    }
    let sizes = [(Seqs, 2), (Context, 16)];
    assert_eq!(fused(&g, &sizes, "cuda_kda_decay"), (layers, vec![]));
}

#[test]
fn kda_tp2() {
    let c = lowering_config();
    let g = stepper::<Plain>(&c);
    let sharded = shard(&g, &Parts::even(2)).unwrap().graph.wired(DType::F32);
    for rows in [1, 8, 16] {
        let sizes = [(Seqs, 1), (Rows, rows), (Context, 64)];
        check_rank(&sharded, &sizes, "cuda_kda_ab", AB_KERNELS);
    }
    let sizes = [(Seqs, 1), (Rows, 32), (Context, 64)];
    check_rank(&sharded, &sizes, "cuda_kda_decay", DECAY_KERNELS);
}

#[test]
fn headless_mhc_tp2() {
    use tessera_graph::{DimName::*, Role};
    use tessera_graph_passes::{MoeShard::Tp, OwnOpts, own_rows_opts, shard_mode};
    use tessera_lower::form::{BF16_FORM as BF16, FP8_FORM as FP8};
    use tessera_lower::{
        Cluster, Compute, Device, Pins, Platform, Recipe, Settings, Wants, ZoneKind, lower_upto,
    };
    let mut cfg = Config::glm53f(8, 4096);
    (
        cfg.stack.layers,
        cfg.dense_layers,
        cfg.is_kda,
        cfg.stack.taps,
    ) = (2, 1, vec![true, false], vec![1]);
    let (g, mut pins) = (stepper::<Plain>(&cfg), Pins::all(BF16));
    (pins.activations, pins.outputs, pins.kept) = (BF16, BF16, FP8);
    let sh = shard_mode(&g, &Parts::even(2), &pins.shares(&g), Tp)
        .unwrap()
        .graph
        .wired(DType::Bf16);
    let ow = own_rows_opts(&sh, OwnOpts::PLAIN).unwrap();
    let mut r = Recipe {
        pins,
        compute: Compute::Bf16,
        ..Default::default()
    };
    r.shape.set("mhc_post_rms:enable,rows=1..255", 0).unwrap();
    let dev = Device::guess(&Settings::default())
        .on(Platform::preset("cuda", "sm_121").unwrap())
        .with(&r)
        .zoned(Cluster::mesh(2, ZoneKind::Gpu))
        .ranked(vec![0, 1])
        .as_rank(0);
    let taps = Wants::role(&sh, 0, Role::Taps);
    for (gr, rows) in [(&sh, &[1u64, 16, 128, 256][..]), (&ow, &[256, 512])] {
        for &n in rows {
            let sz = [
                (Seqs, 8),
                (Rows, n),
                (Context, 4096),
                (Segments, 1),
                (Picks, 1),
            ];
            for w in [Wants::NONE, Wants::ALL, taps] {
                let p = lower_upto(gr, 0, w, &sz, &[Context, Segments], &dev).unwrap();
                assert!(
                    p.steps
                        .iter()
                        .all(|s| s.kernel.name() != "cuda_mhc_post_rms_pre")
                );
            }
        }
    }
}
