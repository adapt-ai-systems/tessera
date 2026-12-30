use crate::ops::{
    Glm53Rope, apply_rope_interleaved, layer_norm_f32, mla_absorbed_decode, rms_norm_f32,
    route_glm53_par,
};
use tessera_ax8860::qwen4::gguf::{bf16_to_f32, f32_to_bf16};
use tessera_ax8860::qwen4::pool::ThreadPool;

#[test]
fn glm53_ops_math() {
    let x = [1.0f32, 2.0, 3.0, 4.0];
    let w = [1.0f32; 4];
    let b = [0.5f32; 4];
    let mut out = [0.0f32; 4];
    rms_norm_f32(&x, &w, 1e-5, &mut out);
    assert!((out[0] - 1.0 / 7.5f32.sqrt()).abs() < 1e-4);
    layer_norm_f32(&x, &w, &b, 1e-5, &mut out);
    assert!((out.iter().sum::<f32>() / 4.0 - 0.5).abs() < 1e-4);

    let rope = Glm53Rope::build(4, 8, 8.0e6);
    let (cos, sin) = rope.slice(3);
    let mut v = [1.0f32, 0.5, -0.25, 0.75];
    let n0: f32 = v.iter().map(|a| a * a).sum();
    apply_rope_interleaved(&mut v, cos, sin);
    let n1: f32 = v.iter().map(|a| a * a).sum();
    assert!((n0 - n1).abs() < 1e-5);

    let rw: Vec<f32> = (0..16 * 4).map(|i| ((i as f32) * 0.13).sin()).collect();
    let bias: Vec<f32> = (0..16).map(|i| (i as f32) * 0.01).collect();
    let pool = ThreadPool::new(2);
    let (ids, wts) = route_glm53_par(&pool, &x, &rw, &bias, 16, 4, 2.5);
    assert_eq!(ids.len(), 4);
    assert!((wts.iter().sum::<f32>() - 2.5).abs() < 1e-4);

    let (heads, nope, rope_d, kv_lat, v_dim) = (2usize, 4usize, 4usize, 8usize, 4usize);
    let q_bf16 = vec![f32_to_bf16(0.5); heads * (nope + rope_d)];
    let kv_cache = vec![f32_to_bf16(0.25); 3 * (kv_lat + rope_d)];
    let kv_b = vec![f32_to_bf16(0.5); heads * (nope + v_dim) * kv_lat];
    let mut mla_out = vec![0u16; heads * v_dim];
    mla_absorbed_decode(
        &pool,
        &q_bf16,
        cos,
        sin,
        &kv_cache,
        3,
        None,
        &kv_b,
        heads,
        nope,
        rope_d,
        kv_lat,
        v_dim,
        0.35,
        &mut mla_out,
    );
    assert!(mla_out.iter().all(|&u| bf16_to_f32(u).is_finite()));
}
