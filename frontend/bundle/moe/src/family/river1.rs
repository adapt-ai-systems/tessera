//! River-1 Base (`river_1` / `River1ForCausalLM`) config, rules, and offer.

use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tessera_bundle_core::Weights;
use tessera_bundle_core::arch::{Arch, Ask, Built, Spot, push_routed, push_rules, streamed};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::parts::{Cut, Part, from_opened};
use tessera_checkpoint::{Offer, RawSpan, Slice, Stored};
use tessera_engine::river1::{
    AttnCfg, Config, EngramCfg, MhcCfg, Moe, MoeCfg, RotatedMoe, program, ssmax_table, stepper,
};
use tessera_engine::{Filed, PleConfig, Stack};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type Read<T> = std::result::Result<T, tessera_checkpoint::Error>;

const SSMAX_KEY: &str = "__river1.ssmax";

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn row_span(
    name: &str,
    rows: (usize, usize),
    stride: usize,
    len: usize,
) -> Read<std::ops::Range<usize>> {
    let lo = rows.0.checked_mul(stride);
    let hi = rows
        .0
        .checked_add(rows.1)
        .and_then(|e| e.checked_mul(stride));
    match (lo, hi) {
        (Some(lo), Some(hi)) if hi <= len => Ok(lo..hi),
        _ => Err(tessera_checkpoint::Error::DType(format!(
            "{name}: row range {rows:?} out of bounds"
        ))),
    }
}

/// Injects SSMax table, reverses 4-tap convs, and hooks `(f)` transpose.
pub(crate) struct River1Offer {
    inner: Box<dyn Offer>,
    synthetic: HashMap<String, (Vec<usize>, Vec<f32>)>,
    /// Chronological 4-tap short-conv stacks (`[w3, w2, w1, w0]`).
    convs: HashMap<String, (Vec<String>, usize, Stored)>,
}

impl River1Offer {
    pub(crate) fn new(inner: Box<dyn Offer>, cfg: &Config) -> Self {
        let mut synthetic = HashMap::new();
        if cfg.attn.global_ssmax {
            let max_pos = cfg.stack.max_context as usize;
            let table = ssmax_table(max_pos, cfg.attn.global_ssmax_clipped);
            synthetic.insert(SSMAX_KEY.into(), (vec![max_pos, 1], table));
        }
        let slices = inner.slices();
        let convs = collect_convs(&slices, cfg.attn.short_conv_kernel as usize);
        Self {
            inner,
            synthetic,
            convs,
        }
    }

    fn is_virtual(&self, name: &str) -> bool {
        self.synthetic.contains_key(name) || self.convs.contains_key(name)
    }

    /// Hook for `(f)`: checkpoint matrices needing `[in, out]` transpose.
    pub(crate) fn needs_transpose(_name: &str) -> bool {
        false
    }

    fn stack_conv_f32(&self, taps: &[String], width: usize) -> Read<Vec<f32>> {
        let k = taps.len();
        let mut raw = Vec::with_capacity(k);
        for key in taps {
            let tap = self.inner.floats(key)?;
            if tap.len() != width {
                return Err(tessera_checkpoint::Error::DType(format!(
                    "{key}: conv tap width {} != {width}",
                    tap.len()
                )));
            }
            raw.push(tap);
        }
        let mut out = vec![0.0f32; width * k];
        for c in 0..width {
            for (j, tap) in raw.iter().enumerate() {
                out[c * k + j] = tap[c];
            }
        }
        Ok(out)
    }

    fn stack_conv_bytes(&self, taps: &[String], width: usize, stored: Stored) -> Read<Vec<u8>> {
        let elem = match stored.name() {
            "bf16" | "f16" => 2usize,
            "f32" => 4usize,
            other => {
                return Err(tessera_checkpoint::Error::DType(format!(
                    "short conv unsupported dtype {other}"
                )));
            }
        };
        let k = taps.len();
        let want = width * elem;
        let mut raw = Vec::with_capacity(k);
        for key in taps {
            let tap = self.inner.packed(key)?;
            if tap.len() != want {
                return Err(tessera_checkpoint::Error::DType(format!(
                    "{key}: conv tap bytes {} != {want}",
                    tap.len()
                )));
            }
            raw.push(tap);
        }
        let mut out = vec![0u8; width * k * elem];
        for c in 0..width {
            for (j, tap) in raw.iter().enumerate() {
                let dst = (c * k + j) * elem;
                let src = c * elem;
                out[dst..dst + elem].copy_from_slice(&tap[src..src + elem]);
            }
        }
        Ok(out)
    }
}

/// Groups `*.weight.{0..k-1}` into chronological `[w_{k-1}, ..., w_0]` stacks.
fn collect_convs(slices: &[Slice], kernel: usize) -> HashMap<String, (Vec<String>, usize, Stored)> {
    let mut by_prefix: HashMap<&str, Vec<(usize, &Slice)>> = HashMap::new();
    for s in slices {
        let Some((prefix, idx_str)) = s.name.rsplit_once(".weight.") else {
            continue;
        };
        let Ok(idx) = idx_str.parse::<usize>() else {
            continue;
        };
        if s.shape.len() == 1 {
            by_prefix.entry(prefix).or_default().push((idx, s));
        }
    }
    let mut out = HashMap::new();
    for (prefix, mut parts) in by_prefix {
        if parts.len() != kernel {
            continue;
        }
        parts.sort_by_key(|(idx, _)| *idx);
        if !(0..kernel).all(|i| parts[i].0 == i) {
            continue;
        }
        let width = parts[0].1.shape[0];
        let stored = parts[0].1.stored;
        if !parts
            .iter()
            .all(|(_, s)| s.shape[0] == width && s.stored == stored)
        {
            continue;
        }
        // Reverse lag order to chronological `[w3, w2, w1, w0]`.
        let taps: Vec<String> = parts
            .into_iter()
            .rev()
            .map(|(_, s)| s.name.clone())
            .collect();
        out.insert(format!("{prefix}.weight"), (taps, width, stored));
    }
    out
}

impl Offer for River1Offer {
    fn slices(&self) -> Vec<Slice> {
        let mut out = self.inner.slices();
        for (k, (shape, _)) in &self.synthetic {
            out.push(Slice {
                name: k.clone(),
                shape: shape.clone(),
                stored: Stored::F32,
            });
        }
        for (k, (taps, width, stored)) in &self.convs {
            out.push(Slice {
                name: k.clone(),
                shape: vec![*width, taps.len()],
                stored: *stored,
            });
        }
        out
    }

    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        if let Some((_, v)) = self.synthetic.get(name) {
            return Ok(v.clone());
        }
        if let Some((taps, width, _)) = self.convs.get(name) {
            return self.stack_conv_f32(taps, *width);
        }
        if Self::needs_transpose(name) {
            return self.inner.floats(name);
        }
        self.inner.floats(name)
    }

    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        if let Some((_, v)) = self.synthetic.get(name) {
            return Ok(f32_bytes(v));
        }
        if let Some((taps, width, stored)) = self.convs.get(name) {
            return self.stack_conv_bytes(taps, *width, *stored);
        }
        self.inner.packed(name)
    }

    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<f32>> {
        if self.is_virtual(name) {
            let all = self.floats(name)?;
            let cols = self
                .synthetic
                .get(name)
                .map(|(sh, _)| sh.get(1).copied().unwrap_or(1))
                .or_else(|| self.convs.get(name).map(|(t, _, _)| t.len()))
                .unwrap_or(1);
            let span = row_span(name, rows, cols, all.len())?;
            return Ok(all[span].to_vec());
        }
        self.inner.float_rows(name, rows)
    }

    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        if let Some((shape, v)) = self.synthetic.get(name) {
            let cols = shape.get(1).copied().unwrap_or(1);
            let span = row_span(name, rows, cols, v.len())?;
            return Ok(f32_bytes(&v[span]));
        }
        if let Some((taps, width, stored)) = self.convs.get(name) {
            let all = self.stack_conv_bytes(taps, *width, *stored)?;
            let elem = if stored.name() == "f32" { 4 } else { 2 };
            let stride = taps.len() * elem;
            let span = row_span(name, rows, stride, all.len())?;
            return Ok(all[span].to_vec());
        }
        self.inner.packed_rows(name, rows)
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        match self.is_virtual(name) {
            true => self.packed_rows(name, rows),
            false => self.inner.packed_share(name, rows),
        }
    }

    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Read<Vec<u8>> {
        match (self.is_virtual(name), axis) {
            (true, 0) => self.packed_rows(name, range),
            (true, _) => self.packed(name),
            (false, _) => self.inner.packed_axis(name, axis, range),
        }
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Read<Vec<u8>> {
        match self.is_virtual(name) {
            true => self.packed(name),
            false => self.inner.packed_axes(name, axis0, inner),
        }
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        match self.is_virtual(name) {
            true => None,
            false => self.inner.filed(name),
        }
    }

    fn raw_span(&self, name: &str) -> Read<Option<RawSpan>> {
        match self.is_virtual(name) {
            true => Ok(None),
            false => self.inner.raw_span(name),
        }
    }

    fn is_decoded_float(&self, name: &str) -> bool {
        !self.is_virtual(name) && self.inner.is_decoded_float(name)
    }

    tessera_checkpoint::forward_offer!(
        self.inner, name => name;
        notes, origin, mixed_widths, share_align, i64s, max_readers, input_scale,
    );
}

#[derive(Deserialize)]
struct HfEngram {
    dim: u64,
    heads: u64,
    max_ngram: u64,
    layers: Vec<u64>,
    table_rows: BTreeMap<String, u64>,
}

#[derive(Default, Deserialize)]
struct HfContract {
    #[serde(default = "default_true")]
    engram_gate_smooth: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct HfRiver1 {
    vocab_size: u64,
    hidden_size: u64,
    num_hidden_layers: u64,
    num_attention_heads: u64,
    head_dim: u64,
    local_kv_heads: Option<u64>,
    global_kv_heads: Option<u64>,
    sliding_window: Option<u64>,
    global_every: Option<u64>,
    final_layer_global: Option<bool>,
    global_mla_projected: Option<bool>,
    global_mla_latent_dim: Option<u64>,
    global_mla_kv_heads: Option<u64>,
    global_mla_head_dim: Option<u64>,
    global_ssmax: Option<bool>,
    global_ssmax_clipped: Option<bool>,
    rope_theta: Option<f32>,
    rotary_dim: Option<u64>,
    rope_on_global_layers: Option<bool>,
    qk_norm_eps: Option<f32>,
    qk_mult: Option<f32>,
    exclusive_self_attention_eps: Option<f32>,
    short_conv_kernel: Option<u64>,
    layer_norm_eps: Option<f32>,
    gated_norm_rank: Option<u64>,
    gated_norm_sites: Option<Vec<String>>,
    mhc_streams: Option<u64>,
    mhc_sinkhorn_iters: Option<u64>,
    mhc_eps: Option<f32>,
    mhc_pre_simplex: Option<bool>,
    mhc_post_softcap: Option<f32>,
    mhc_pre_softcap: Option<f32>,
    num_experts: u64,
    num_experts_per_token: u64,
    expert_intermediate_size: u64,
    latent_dim: u64,
    num_shared_experts: Option<u64>,
    shared_expert_intermediate_size: Option<u64>,
    dense_layers: Option<u64>,
    dense_ffn_intermediate_dim: Option<u64>,
    router_fp32_first_layers: Option<u64>,
    router_combine_sum: Option<f32>,
    router_combine_eps: Option<f32>,
    engram_config: Option<HfEngram>,
    #[serde(default)]
    numerical_contract: HfContract,
}

/// Parses a River-1 `config.json` into engine `Config`.
pub fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    let h: HfRiver1 = serde_json::from_str(json)?;
    let sizes = [
        h.vocab_size,
        h.hidden_size,
        h.num_hidden_layers,
        h.num_attention_heads,
        h.head_dim,
        h.expert_intermediate_size,
    ];
    let engram = match h.engram_config {
        Some(e) if !e.layers.is_empty() => {
            let mut rows = Vec::with_capacity(e.layers.len());
            for &l in &e.layers {
                let n = *e
                    .table_rows
                    .get(&l.to_string())
                    .ok_or_else(|| format!("missing engram table_rows for layer {l}"))?;
                rows.push((l, n));
            }
            Some(EngramCfg {
                dim: e.dim,
                heads: e.heads,
                max_ngram: e.max_ngram,
                layers: e.layers,
                table_rows: rows,
                smooth_gate: h.numerical_contract.engram_gate_smooth,
            })
        }
        _ => None,
    };
    let sites = h.gated_norm_sites.unwrap_or_else(|| {
        vec![
            "embedding".into(),
            "attention".into(),
            "mlp".into(),
            "readout".into(),
        ]
    });
    Ok(Config {
        stack: Stack::sized(sizes, seqs, context),
        attn: AttnCfg {
            local_kv_heads: h.local_kv_heads.unwrap_or(16),
            global_kv_heads: h.global_kv_heads.unwrap_or(8),
            sliding_window: h.sliding_window.unwrap_or(2048),
            global_every: h.global_every.unwrap_or(4),
            final_layer_global: h.final_layer_global.unwrap_or(true),
            global_mla_projected: h.global_mla_projected.unwrap_or(true),
            mla_latent_dim: h.global_mla_latent_dim.unwrap_or(h.hidden_size / 16),
            mla_kv_heads: h.global_mla_kv_heads.unwrap_or(h.hidden_size / 256),
            mla_head_dim: h.global_mla_head_dim.unwrap_or(128),
            global_ssmax: h.global_ssmax.unwrap_or(true),
            global_ssmax_clipped: h.global_ssmax_clipped.unwrap_or(true),
            rope_theta: h.rope_theta.unwrap_or(10_000.0),
            rotary_dim: h.rotary_dim.unwrap_or(64),
            rope_on_global: h.rope_on_global_layers.unwrap_or(false),
            qk_norm_eps: h.qk_norm_eps.unwrap_or(1e-6),
            qk_mult: h.qk_mult.unwrap_or(1.3),
            xsa_eps: h.exclusive_self_attention_eps.unwrap_or(1e-6),
            short_conv_kernel: h.short_conv_kernel.unwrap_or(4),
        },
        mhc: MhcCfg {
            streams: h.mhc_streams.unwrap_or(4),
            sinkhorn_iters: h.mhc_sinkhorn_iters.unwrap_or(20),
            eps: h.mhc_eps.unwrap_or(1e-6),
            pre_simplex: h.mhc_pre_simplex.unwrap_or(true),
            post_softcap: h.mhc_post_softcap,
            pre_softcap: h.mhc_pre_softcap,
        },
        moe: MoeCfg {
            experts: h.num_experts,
            top_k: h.num_experts_per_token,
            latent_dim: h.latent_dim,
            num_shared: h.num_shared_experts.unwrap_or(2),
            shared_ffn: h.shared_expert_intermediate_size.unwrap_or(4096),
            dense_layers: h.dense_layers.unwrap_or(0),
            dense_ffn: h.dense_ffn_intermediate_dim.unwrap_or(4096),
            fp32_router_layers: h.router_fp32_first_layers.unwrap_or(1),
            combine_sum: h.router_combine_sum.unwrap_or(2.5),
            combine_eps: h.router_combine_eps.unwrap_or(1e-9),
        },
        layer_norm_eps: h.layer_norm_eps.unwrap_or(1e-5),
        gated_norm_rank: h.gated_norm_rank.unwrap_or(128),
        gated_norm_sites: sites,
        engram,
    })
}

fn push_norm(r: &mut Vec<Rule>, p: &str, gated: bool) {
    r.push((format!("{p}.norm"), format!("{p}.norm")));
    if gated {
        push_rules(
            r,
            &format!("{p}.gated_norm"),
            &format!("{p}.gated_norm"),
            "w_down w_up",
        );
    }
}

fn push_mhc(r: &mut Vec<Rule>, p: &str) {
    push_rules(r, p, p, "projection scale pre_bias post_bias residual_bias");
}

/// Maps traced River-1 weights to checkpoint tensor names.
pub(crate) fn rules(c: &Config, rotated: bool) -> Vec<Rule> {
    let mut r = vec![
        ("token_embed".into(), "token_embed".into()),
        ("output_proj".into(), "output_proj".into()),
    ];
    push_norm(&mut r, "embed", c.has_gated_norm("embedding"));
    if c.attn.global_ssmax {
        r.push(("ssmax".into(), SSMAX_KEY.into()));
    }
    for l in 0..c.stack.layers as usize {
        let at = format!("layers.{l}");
        if c.engram_slot(l).is_some() {
            push_rules(
                &mut r,
                &format!("{at}.engram"),
                &format!("{at}.engram"),
                "wkv q k",
            );
        }
        let attn = format!("{at}.attn");
        push_mhc(&mut r, &format!("{attn}.mhc"));
        push_norm(&mut r, &attn, c.has_gated_norm("attention"));
        if c.is_mla(l) {
            push_rules(
                &mut r,
                &attn,
                &attn,
                "w_q w_c sconv_c.weight=sconv_c w_k w_v attn_gate w_o",
            );
        } else {
            push_rules(
                &mut r,
                &attn,
                &attn,
                "w_q w_k sconv_k.weight=sconv_k w_v attn_gate w_o",
            );
        }
        r.push((
            format!("{at}.sconv_attn.weight"),
            format!("{at}.sconv_attn"),
        ));

        let mlp = format!("{at}.mlp");
        push_mhc(&mut r, &format!("{mlp}.mhc"));
        push_norm(&mut r, &mlp, c.has_gated_norm("mlp"));
        if c.is_dense(l) {
            push_rules(
                &mut r,
                &format!("{mlp}.dense"),
                &format!("{mlp}.dense"),
                "gate=w_gate up=w_up down=w_down",
            );
        } else {
            push_rules(
                &mut r,
                &mlp,
                &mlp,
                "router router_bias w_latent_down latent_norm w_latent_up",
            );
            if rotated {
                push_routed(&mut r, (&mlp, "", &format!("{mlp}.experts")), true);
            } else {
                push_rules(
                    &mut r,
                    &mlp,
                    &format!("{mlp}.expert_mlp"),
                    "gate=w_gate up=w_up down=w_down",
                );
            }
            for j in 0..c.moe.num_shared as usize {
                let sp = format!("{at}.shared.{j}");
                push_rules(&mut r, &sp, &sp, "gate=w_gate up=w_up down=w_down");
            }
        }
        r.push((format!("{at}.sconv_mlp.weight"), format!("{at}.sconv_mlp")));
    }
    push_rules(&mut r, "final.mhc", "final.mhc", "projection scale bias");
    push_norm(&mut r, "final", c.has_gated_norm("readout"));
    r
}

fn build(ask: &Ask, is_step: bool) -> Result<Built> {
    let cfg = parse_config(ask.json, ask.sizes)?;
    let inner = tessera_bundle_core::offer_for(ask.dir, ask.manifest, ask.overrides)?;
    let offer: Box<dyn Offer> = Box::new(River1Offer::new(inner, &cfg));
    streamed(
        offer,
        ask,
        is_step,
        cfg,
        |c| &mut c.stack,
        rules,
        [
            program::<Moe>,
            stepper::<Moe>,
            program::<RotatedMoe>,
            stepper::<RotatedMoe>,
        ],
    )
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let cfg = parse_config(cut.json, cut.sized(2048))?;
    let layers = cfg.stack.layers;
    let open_cfg = cfg.clone();
    let open = move |dir: &Path, manifest: Option<&str>| -> Result<Box<dyn Offer>> {
        let inner = tessera_bundle_core::offer(dir, manifest)?;
        Ok(Box::new(River1Offer::new(inner, &open_cfg)))
    };
    from_opened(
        cut,
        cfg,
        layers,
        rules,
        [stepper::<Moe>, stepper::<RotatedMoe>],
        open,
    )
}

/// Hook for slice `(f)`: SplitMix64 `engram.json` host PLE loader.
fn ple(_ask: &Ask, _: &Weights) -> Result<Option<PleConfig>> {
    Ok(None)
}

tessera_bundle_core::arch!(
    "river1",
    [
        Spot::Type("river_1"),
        Spot::Class("River1ForCausalLM"),
    ],
    step: |_, ask| build(ask, true),
    forward: |_, ask| build(ask, false),
    part: part,
    ple: ple,
);
