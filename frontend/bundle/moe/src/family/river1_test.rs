use super::ds41_test::covers;
use super::river1::{River1Offer, parse_config, rules};
use std::collections::HashMap;
use tessera_bundle_core::arch::spot;
use tessera_bundle_core::testing::{FloatOffer, slice};
use tessera_checkpoint::{Offer, Stored};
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

#[test]
fn river1_rules_cover() {
    assert_eq!(spot(SAMPLE_CFG).unwrap().name, "river1");
    let cfg = parse_config(SAMPLE_CFG, [2, 4096]).unwrap();
    assert_eq!(cfg.stack.layers, 62);
    assert_eq!(cfg.moe.experts, 1536);
    assert_eq!(cfg.engram.as_ref().unwrap().layers, vec![1, 30]);
    assert!(cfg.is_mla(3) && cfg.is_mla(61) && !cfg.is_global(0));

    let sm = Config::small();
    covers(&stepper::<Moe>(&sm), &rules(&sm, false));
    covers(&stepper::<RotatedMoe>(&sm), &rules(&sm, true));

    let mut slices = Vec::new();
    let mut floats = HashMap::new();
    for i in 0..4 {
        let name = format!("layers.0.sconv_attn.weight.{i}");
        slices.push(slice(&name, [2], Stored::F32));
        floats.insert(name, vec![(i * 10 + 1) as f32, (i * 10 + 2) as f32]);
    }
    let wrapped = River1Offer::new(Box::new(FloatOffer { slices, floats }), &sm);
    assert!(!River1Offer::needs_transpose("token_embed"));
    let stacked = wrapped.floats("layers.0.sconv_attn.weight").unwrap();
    // Chronological [w3, w2, w1, w0] per channel.
    assert_eq!(stacked, vec![31.0, 21.0, 11.0, 1.0, 32.0, 22.0, 12.0, 2.0]);
    let row1 = wrapped
        .float_rows("layers.0.sconv_attn.weight", (1, 1))
        .unwrap();
    assert_eq!(row1, vec![32.0, 22.0, 12.0, 2.0]);
    let bytes = wrapped.packed("layers.0.sconv_attn.weight").unwrap();
    assert_eq!(bytes.len(), 8 * 4);
    let ss = wrapped.floats("__river1.ssmax").unwrap();
    assert_eq!(ss, tessera_engine::river1::ssmax_table(16, true));
}
