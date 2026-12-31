//! Whole decoders on the simulated AX8860P against the reference.
use tessera_ax8860_axk::testutil::{bf16_pins, decode};
use tessera_models_core::shared::{Stack, Swiglu};
use tessera_models_dense::decoder::{Config, Moe, stepper};
use tessera_rules as _;
use tessera_trace::Norm;

#[test]
fn decoders_match() {
    let qwen3 = stepper::<Norm, Swiglu>(&Config::qwen3_small());
    assert!(decode(&qwen3, bf16_pins()) < 3e-2);
    // Quantized experts need 512 inputs. Routing has bf16 near ties.
    let wide = Stack::sized([64, 512, 2, 2, 64, 512], 4, 16);
    for (stack, form) in [(Stack::small(64, 32, 128), "bf16"), (wide, "mxfp4p")] {
        let mut moe = Config::qwen3_moe_small();
        (moe.stack, moe.experts, moe.top_k) = (stack, 16, 4);
        let form = tessera_lower::form::named(form).unwrap();
        let pins = bf16_pins().pin("*.input", form).pin("*.output", form);
        assert!(decode(&stepper::<Norm, Moe>(&moe), pins) < 5e-2);
    }
}
