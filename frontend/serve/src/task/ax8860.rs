//! AX8860P 4-chip C2C serving loop wired into `tessera-serve`.

use super::generate::seated;
use super::intake::Waker;
use super::{Load, phase};
use std::time::Instant;
use tessera_engine::note;
use tessera_engine::turns::Turn;
use tessera_engine::{
    AxBatch, AxConfig, AxEngine, AxParked, Fair, Settings, ax_tune, resolve_ax_worker,
};
use tessera_tasks::{Generate, Steer};

/// Built-in DeepSeek-V4.1 Jinja template when checkpoint omits one.
const DS41_CHAT_TEMPLATE: &str = include_str!("ds41.jinja");

/// Injects the built-in DS4.1 template when none is present.
fn fallback_chat_cfg(
    meta: &tessera_bundle::ChatConfig,
    tok: &tessera_tokenize::hf::Hf,
) -> Option<tessera_bundle::ChatConfig> {
    if tok.id("<｜User｜>").is_none() || tok.id("<｜Assistant｜>").is_none() {
        return None;
    }
    let mut cfg: serde_json::Value =
        serde_json::from_str(&meta.text).unwrap_or_else(|_| serde_json::json!({}));
    if let Some(obj) = cfg.as_object_mut() {
        obj.insert(
            "chat_template".into(),
            serde_json::Value::String(DS41_CHAT_TEMPLATE.into()),
        );
    }
    Some(tessera_bundle::ChatConfig {
        dir: meta.dir.clone(),
        text: cfg.to_string(),
    })
}

/// Builds basename and quant-stripped aliases for `model_dir`.
fn model_aliases(model_dir: &std::path::Path) -> Vec<String> {
    let Some(base) = model_dir.file_name().and_then(|s| s.to_str()) else {
        return Vec::new();
    };
    let mut out = vec![base.to_string()];
    for sfx in ["-NVFP4", "-FP8", "-BF16", "-AWQ", "-GPTQ"] {
        if let Some(stem) = base.strip_suffix(sfx)
            && !stem.is_empty()
            && !out.iter().any(|s| s == stem)
        {
            out.push(stem.to_string());
        }
    }
    out
}

/// Loads DeepSeek-V4.1-Flash on 4-chip AX8860P and serves requests.
pub(super) fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let recall = crate::recall::open(load, &settings)?;
    let meta = phase(&o.progress, "read metadata", |_| {
        tessera_bundle::load_meta(&o.model, &o.config).map_err(|e| e.to_string())
    })?;
    let mut chat = tessera_tasks::open_chat(
        Some(&meta.chat),
        o.default_effort.as_deref(),
        o.default_thinking_budget,
        &meta.tokenizer,
    )?;
    if chat.template.is_none()
        && let Some(fallback) = fallback_chat_cfg(&meta.chat, &meta.tokenizer)
    {
        chat = tessera_tasks::open_chat(
            Some(&fallback),
            o.default_effort.as_deref(),
            o.default_thinking_budget,
            &meta.tokenizer,
        )?;
    }
    let max_batch = o.slots.clamp(1, 16);
    let (mtp, mtp_steps) = match load.given("--mtp") {
        Some("auto") => (true, 2),
        Some(v) => {
            let k = v.parse::<usize>().unwrap_or(0);
            (k > 0, k.clamp(1, 5))
        }
        None => (false, 2),
    };
    let worker_env = tessera_frontend_settings::ax8860_worker();
    let tune = ax_tune(&o.knobs());
    let ax_cfg = AxConfig {
        model_dir: o.model.clone(),
        worker_bin: resolve_ax_worker(worker_env.as_deref()),
        max_batch,
        max_seq: o.max_model_len.max(64),
        max_layers: o.config.layer_limit(),
        c2c_channels: tune.c2c_channels,
        mtp,
        mtp_steps,
        profile: settings.profile.is_some(),
        tune,
    };
    let seat = load.seat();
    let mut engine = enter_ax(&seat, &ax_cfg, o)?;
    let mut stop = meta.stop;
    let eos = engine.eos_token_id();
    if !stop.contains(&eos) {
        stop.push(eos);
    }
    let mut generate = Generate {
        steer: Steer::Guided(None),
        tokenizer: meta.tokenizer,
        template: chat.template,
        response: chat.response,
        stop,
        sampling: true,
        vision: None,
        audio: None,
        loop_guard: tessera_loopguard::Spec::parse_all(&o.loop_guards)?,
    };
    generate
        .mark_data(meta.config.as_deref())
        .map_err(|e| e.to_string())?;
    let waker = Waker::Seat(seat.asker());
    load.beside
        .lock()
        .expect("the beside lock")
        .aliases
        .extend(model_aliases(&o.model));
    let mut jobs = seated(load, generate, false, waker, None, recall);
    let mut parked = AxParked::default();
    loop {
        let idle = engine.idle_handle();
        let mut batch = AxBatch::resumed(&mut engine, Box::new(Fair), parked);
        if let Some(rows) = o.max_batch_rows {
            batch.budget(rows);
        }
        parked = loop {
            match seat.next() {
                Turn::Step { admit } => batch.admitting(admit),
                Turn::Leave => break batch.park().map_err(|e| e.to_string())?,
                Turn::Load => continue,
            }
            if !batch.busy() {
                idle.park().map_err(|e| e.to_string())?;
            }
            let ready = jobs.ready(batch.busy());
            super::priority::drain_jobs(&mut batch, ready, load.priority.as_ref());
            if batch.busy()
                && let Some(gates) = &load.priority
            {
                gates.output.yield_to();
                gates.input.yield_to();
            }
            batch.step().map_err(|e| e.to_string())?;
            seat.stepped((batch.busy(), batch.running()), batch.bytes());
        };
        drop(engine);
        seat.left();
        engine = enter_ax(&seat, &ax_cfg, o)?;
    }
}

/// Waits for admission, opens AX8860P, and reports bytes.
fn enter_ax(
    seat: &tessera_engine::turns::Seated,
    cfg: &AxConfig,
    o: &crate::start::Options,
) -> Result<AxEngine, String> {
    while seat.next() != Turn::Load {}
    let start = Instant::now();
    let engine = phase(&o.progress, "load ax8860", |_| {
        AxEngine::open(cfg).map_err(|e| e.to_string())
    })?;
    let seconds = start.elapsed().as_secs_f64();
    seat.loaded(engine.bytes(), seconds, engine.memory());
    let name = o.name.as_deref().unwrap_or("model");
    note!(
        o.progress,
        "{name} on {}: ready in {seconds:.1} s",
        engine.device()
    );
    Ok(engine)
}
