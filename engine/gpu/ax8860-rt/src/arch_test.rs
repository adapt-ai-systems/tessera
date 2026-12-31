use crate::arch::AxArch;
use std::fs;

#[test]
fn detect_ax8860_arches() {
    assert_eq!(
        AxArch::parse_config_json(
            r#"{"model_type":"qwen3_5_moe","architectures":["Qwen3_5MoeForCausalLM"]}"#
        )
        .unwrap(),
        AxArch::Qwen4
    );
    assert_eq!(
        AxArch::parse_config_json(
            r#"{"model_type":"deepseek_v4","architectures":["DeepseekV4ForCausalLM"]}"#
        )
        .unwrap(),
        AxArch::DeepSeekV41
    );
    assert_eq!(
        AxArch::parse_config_json(
            r#"{"model_type":"glm_moe_dsa","architectures":["GlmMoeDsaForCausalLM"]}"#
        )
        .unwrap(),
        AxArch::Glm53
    );
    assert!(
        AxArch::parse_config_json(r#"{"model_type":"llama","architectures":["LlamaForCausalLM"]}"#)
            .is_err()
    );
    assert_eq!(AxArch::from_name("ds41"), Some(AxArch::DeepSeekV41));
    assert_eq!(AxArch::from_name("glm53"), Some(AxArch::Glm53));
    assert_eq!(AxArch::from_name("qwen4"), Some(AxArch::Qwen4));
    let tmp = std::path::Path::new("/tmp").join(format!("ax_arch_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    fs::write(tmp.join("qwen4.gguf"), b"GGUF").unwrap();
    assert_eq!(AxArch::detect(&tmp).unwrap(), AxArch::Qwen4);
    fs::write(tmp.join("config.json"), r#"{"model_type":"glm_moe_dsa"}"#).unwrap();
    assert_eq!(AxArch::detect(&tmp).unwrap(), AxArch::Glm53);
    let _ = fs::remove_dir_all(&tmp);
}
