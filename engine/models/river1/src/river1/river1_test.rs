use super::{Config, Moe, RotatedMoe, program, ssmax_table, stepper};
use tessera_graph::{PathSeg, verify};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_testkit::{Noise, max_abs_diff, weights};

fn fill_weights(g: &tessera_graph::Graph, c: &Config) -> Vec<Tensor> {
    let mut ws = weights(g, &mut Noise(461));
    let ss = ssmax_table(c.stack.max_context as usize, c.attn.global_ssmax_clipped);
    for (w, t) in g.weights.iter().zip(&mut ws) {
        let nm = PathSeg::dotted(&w.path);
        if nm == "ssmax" {
            *t = Tensor::f32(t.shape.clone(), ss.clone());
        } else if nm.ends_with(".mhc.scale") {
            *t = Tensor::f32(t.shape.clone(), vec![0.1f32; t.len()]);
        }
    }
    ws
}

#[test]
fn step_parity() {
    let c = Config::small();
    let fwd = program::<Moe>(&c);
    verify(&fwd).unwrap();
    let stp = stepper::<Moe>(&c);
    verify(&stp).unwrap();
    verify(&stepper::<RotatedMoe>(&c)).unwrap();

    let ws = fill_weights(&fwd, &c);
    let (ctx, vocab) = (7usize, c.stack.vocab as usize);
    let toks = vec![3u32, 11, 27, 5, 42, 19, 8];
    let pos: Vec<u32> = (0..ctx as u32).collect();
    let want = run(
        &fwd,
        &ws,
        0,
        &[
            Tensor::u32(vec![1, ctx], toks.clone()),
            Tensor::u32(vec![1, ctx], pos),
        ],
    )
    .unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();

    let mut st = Store::default();
    let mut cur = 0usize;
    for len in [4usize, 1, 1, 1] {
        let ins = [
            Tensor::u32(vec![len], toks[cur..cur + len].to_vec()),
            Tensor::u32(vec![len], (cur as u32..(cur + len) as u32).collect()),
            Tensor::u32(vec![len], vec![0u32; len]),
        ];
        let got = run_kept(&stp, &ws, &mut st, 0, &ins).unwrap()[1]
            .floats()
            .unwrap()
            .to_vec();
        let err = max_abs_diff(&got, &want[cur * vocab..(cur + len) * vocab]);
        assert!(err < 1e-4, "step mismatch at cur={cur} len={len}: {err}");
        cur += len;
    }
}
