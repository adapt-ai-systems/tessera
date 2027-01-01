use super::ds41_test::covers;
use super::river1::{River1Offer, parse_config, rules};
use std::collections::HashMap;
use tessera_bundle_core::arch::spot;
use tessera_bundle_core::names::resolve;
use tessera_bundle_core::testing::{FloatOffer, slice};
use tessera_checkpoint::{Offer, Slice, Stored};
use tessera_engine::river1::{Config, Moe, RotatedMoe, stepper};

const SAMPLE_CFG: &str = concat!(
    r#"{"architectures":["River1ForCausalLM"],"model_type":"river_1","vocab_size":128256,"#,
    r#""hidden_size":8192,"num_hidden_layers":62,"num_attention_heads":64,"head_dim":128,"#,
    r#""local_kv_heads":16,"global_kv_heads":8,"sliding_window":2048,"global_every":4,"#,
    r#""final_layer_global":true,"global_mla_projected":true,"global_mla_latent_dim":512,"#,
    r#""global_mla_kv_heads":32,"global_mla_head_dim":128,"global_ssmax":true,"#,
    r#""global_ssmax_clipped":true,"rope_theta":10000.0,"rotary_dim":64,"#,
    r#""rope_on_global_layers":false,"qk_norm_eps":1e-6,"qk_mult":1.3,"#,
    r#""exclusive_self_attention_eps":1e-6,"short_conv_kernel":4,"layer_norm_eps":1e-5,"#,
    r#""gated_norm_rank":128,"gated_norm_sites":["embedding","attention","mlp","readout"],"#,
    r#""mhc_streams":4,"mhc_sinkhorn_iters":20,"mhc_eps":1e-6,"mhc_pre_simplex":true,"#,
    r#""mhc_post_softcap":3.0,"mhc_pre_softcap":null,"num_experts":1536,"#,
    r#""num_experts_per_token":16,"expert_intermediate_size":2048,"latent_dim":4096,"#,
    r#""num_shared_experts":2,"shared_expert_intermediate_size":4096,"dense_layers":0,"#,
    r#""router_fp32_first_layers":1,"router_combine_sum":2.5,"router_combine_eps":1e-9,"#,
    r#""engram_config":{"dim":160,"heads":8,"layers":[1,30],"max_ngram":4,"#,
    r#""table_rows":{"1":733337300,"30":733351712}},"#,
    r#""numerical_contract":{"engram_gate_smooth":true}}"#,
);

fn hf_slices(c: &Config) -> Vec<Slice> {
    let (h, v, r, m) = (
        c.stack.hidden as usize,
        c.stack.vocab as usize,
        c.gated_norm_rank as usize,
        c.mhc.streams as usize,
    );
    let (hm, q, kv) = (
        2 * m + m * m,
        (c.stack.heads * c.stack.head_dim) as usize,
        (c.attn.local_kv_heads * c.stack.head_dim) as usize,
    );
    let (lat, mkv, e, ml, int, sh) = (
        c.attn.mla_latent_dim as usize,
        (c.attn.mla_kv_heads * c.attn.mla_head_dim) as usize,
        c.moe.experts as usize,
        c.moe.latent_dim as usize,
        c.stack.ffn as usize,
        c.moe.shared_ffn as usize,
    );
    let mut s = Vec::new();
    let add = |s: &mut Vec<Slice>, n: &str, dims: &[usize], d: Stored| s.push(slice(n, dims, d));
    let conv = |s: &mut Vec<Slice>, p: &str, w: usize| {
        (0..4).for_each(|i| s.push(slice(format!("{p}.weight.{i}"), [w], Stored::F32)));
    };
    for (n, dims, d) in [
        ("token_embed", &[v, h][..], Stored::BF16),
        ("output_proj", &[v, h], Stored::BF16),
        ("embed.norm.weight", &[h], Stored::F32),
        ("embed.gated_norm.w_down", &[r, h], Stored::BF16),
        ("embed.gated_norm.w_up", &[h, r], Stored::BF16),
        ("final.mhc.projection", &[m, m * h], Stored::F32),
        ("final.mhc.scale", &[1], Stored::F32),
        ("final.mhc.bias", &[m], Stored::F32),
        ("final.norm.weight", &[h], Stored::F32),
        ("final.gated_norm.w_down", &[r, h], Stored::BF16),
        ("final.gated_norm.w_up", &[h, r], Stored::BF16),
    ] {
        add(&mut s, n, dims, d);
    }
    for l in 0..c.stack.layers as usize {
        let (at, mlp) = (format!("layers.{l}.attn"), format!("layers.{l}.mlp"));
        for p in [&at, &mlp] {
            for (k, dims, d) in [
                ("mhc.projection", &[hm, m * h][..], Stored::F32),
                ("mhc.scale", &[3], Stored::F32),
                ("mhc.pre_bias", &[m], Stored::F32),
                ("mhc.post_bias", &[m], Stored::F32),
                ("mhc.residual_bias", &[m, m], Stored::F32),
                ("norm.weight", &[h], Stored::F32),
                ("gated_norm.w_down", &[r, h], Stored::BF16),
                ("gated_norm.w_up", &[h, r], Stored::BF16),
            ] {
                add(&mut s, &format!("{p}.{k}"), dims, d);
            }
        }
        add(&mut s, &format!("{at}.w_q"), &[q, h], Stored::BF16);
        if c.is_mla(l) {
            add(&mut s, &format!("{at}.w_c"), &[lat, h], Stored::BF16);
            conv(&mut s, &format!("{at}.sconv_c"), lat);
            add(&mut s, &format!("{at}.w_k"), &[mkv, lat], Stored::BF16);
            add(&mut s, &format!("{at}.w_v"), &[mkv, lat], Stored::BF16);
        } else {
            add(&mut s, &format!("{at}.w_k"), &[kv, h], Stored::BF16);
            conv(&mut s, &format!("{at}.sconv_k"), kv);
            add(&mut s, &format!("{at}.w_v"), &[kv, h], Stored::BF16);
        }
        let ah = c.layer_heads(l) as usize;
        add(&mut s, &format!("{at}.attn_gate"), &[ah, h], Stored::BF16);
        add(&mut s, &format!("{at}.w_o"), &[h, q], Stored::BF16);
        conv(&mut s, &format!("layers.{l}.sconv_attn"), h);
        for (k, dims, d) in [
            ("router", &[e, h][..], Stored::F32),
            ("router_bias", &[e], Stored::F32),
            ("w_latent_down", &[ml, h], Stored::BF16),
            ("latent_norm.weight", &[ml], Stored::F32),
            ("w_latent_up", &[h, ml], Stored::BF16),
            ("expert_mlp.w_gate", &[e, int, ml], Stored::BF16),
            ("expert_mlp.w_up", &[e, int, ml], Stored::BF16),
            ("expert_mlp.w_down", &[e, ml, int], Stored::BF16),
        ] {
            add(&mut s, &format!("{mlp}.{k}"), dims, d);
        }
        for j in 0..c.moe.num_shared as usize {
            for (k, d) in [("w_gate", [sh, h]), ("w_up", [sh, h]), ("w_down", [h, sh])] {
                add(
                    &mut s,
                    &format!("layers.{l}.shared.{j}.{k}"),
                    &d,
                    Stored::BF16,
                );
            }
        }
        conv(&mut s, &format!("layers.{l}.sconv_mlp"), h);
    }
    s
}

#[test]
fn river1_rules_cover() {
    assert_eq!(spot(SAMPLE_CFG).unwrap().name, "river1");
    let cfg = parse_config(SAMPLE_CFG, [2, 4096]).unwrap();
    assert_eq!((cfg.stack.layers, cfg.moe.experts), (62, 1536));
    assert_eq!(cfg.engram.as_ref().unwrap().layers, vec![1, 30]);
    assert!(cfg.is_mla(3) && cfg.is_mla(61) && !cfg.is_global(0));

    let sm = Config::small();
    let stp = stepper::<Moe>(&sm);
    covers(&stp, &rules(&sm, false));
    covers(&stepper::<RotatedMoe>(&sm), &rules(&sm, true));

    // Resolve full HF River-1 keys including 4-tap short convs.
    let hf_offer = River1Offer::new(
        Box::new(FloatOffer {
            slices: hf_slices(&sm),
            floats: HashMap::new(),
        }),
        &sm,
    );
    let claims = resolve(&stp, &hf_offer.slices(), &[&rules(&sm, false)]).unwrap();
    assert_eq!(claims.len(), stp.weights.len());

    let mut slices = Vec::new();
    let mut floats = HashMap::new();
    for i in 0..4 {
        let name = format!("layers.0.sconv_attn.weight.{i}");
        slices.push(slice(&name, [2], Stored::F32));
        floats.insert(name, vec![(i * 10 + 1) as f32, (i * 10 + 2) as f32]);
    }
    let wrapped = River1Offer::new(Box::new(FloatOffer { slices, floats }), &sm);
    assert!(!River1Offer::needs_transpose("token_embed"));
    let k = "layers.0.sconv_attn.weight";
    // Chronological [w3, w2, w1, w0] per channel.
    assert_eq!(
        wrapped.floats(k).unwrap(),
        vec![31.0, 21.0, 11.0, 1.0, 32.0, 22.0, 12.0, 2.0]
    );
    assert_eq!(
        wrapped.float_rows(k, (1, 1)).unwrap(),
        vec![32.0, 22.0, 12.0, 2.0]
    );
    assert_eq!(wrapped.packed(k).unwrap().len(), 8 * 4);
    assert_eq!(
        wrapped.floats("__river1.ssmax").unwrap(),
        tessera_engine::river1::ssmax_table(16, true)
    );
    assert!(
        wrapped.float_rows(k, (1, 2)).is_err() && wrapped.float_rows(k, (usize::MAX, 1)).is_err()
    );
    assert!(
        wrapped.packed_rows(k, (2, 1)).is_err()
            && wrapped.packed_rows("__river1.ssmax", (16, 1)).is_err()
    );

    // Mismatched tap width or dtype is skipped without panicking.
    let bad = River1Offer::new(
        Box::new(FloatOffer {
            slices: vec![
                slice("layers.0.sconv_attn.weight.0", [2], Stored::F32),
                slice("layers.0.sconv_attn.weight.1", [3], Stored::F32),
                slice("layers.0.sconv_attn.weight.2", [2], Stored::F32),
                slice("layers.0.sconv_attn.weight.3", [2], Stored::F32),
                slice("layers.0.sconv_mlp.weight.0", [2], Stored::F32),
                slice("layers.0.sconv_mlp.weight.1", [2], Stored::BF16),
                slice("layers.0.sconv_mlp.weight.2", [2], Stored::F32),
                slice("layers.0.sconv_mlp.weight.3", [2], Stored::F32),
            ],
            floats: HashMap::new(),
        }),
        &sm,
    );
    assert!(bad.floats(k).is_err() && bad.floats("layers.0.sconv_mlp.weight").is_err());
}
