//! Multi-model AX8860P serving loop wired into `tessera-serve`.

use super::generate::seated;
use super::intake::Waker;
use super::{Load, phase};
use std::fs;
use std::path::Path;
use std::time::Instant;
use tessera_bundle::ChatConfig;
use tessera_engine::ax8860::{
    AxBatch, AxConfig, AxEngine, AxParked, c2c_channels, default_max_batch,
};
use tessera_engine::note;
use tessera_engine::turns::Turn;
use tessera_engine::{Fair, Settings};
use tessera_tasks::{Generate, Steer};
use tessera_tokenize::hf::Hf;

/// Dispatches to AX8860P if selected and supported by `load`.
pub(super) fn try_open(load: &Load, settings: &Settings) -> Option<Result<(), String>> {
    if settings.gpu() == Some(tessera_engine::Backend::Ax8860)
        && tessera_engine::ax8860::can_serve(&load.options.model)
    {
        return Some(open(load, settings.clone()));
    }
    None
}

/// Opens the auto-detected AX8860P model and serves HTTP jobs.
pub(super) fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let recall = crate::recall::open(load, &settings)?;
    let cap = default_max_batch(&o.model)?;
    let ax_cfg = AxConfig {
        model_dir: o.model.clone(),
        max_batch: o.slots.clamp(1, cap.max(1)),
        max_seq: o.max_model_len.max(64),
        max_layers: o.layers,
        c2c_channels: c2c_channels(&o.knobs()),
        mtp: load.given("--mtp").is_some(),
        profile: settings.profile.is_some(),
    };
    let (tokenizer, chat, cfg_text) = phase(&o.progress, "read metadata", |_| read_meta(&o.model))?;
    let chat = tessera_tasks::open_chat(
        Some(&chat),
        o.default_effort.as_deref(),
        o.default_thinking_budget,
        &tokenizer,
    )?;
    let seat = load.seat();
    let mut engine = enter_ax(&seat, &ax_cfg, o)?;
    let stop = vec![engine.eos_token_id()];
    let mut generate = Generate {
        steer: Steer::Guided(None),
        tokenizer,
        template: chat.template,
        response: chat.response,
        stop,
        sampling: true,
        vision: None,
        audio: None,
        loop_guard: tessera_loopguard::Spec::parse_all(&o.loop_guards)?,
    };
    generate
        .mark_data(cfg_text.as_deref())
        .map_err(|e| e.to_string())?;
    let waker = Waker::Seat(seat.asker());
    let mut jobs = seated(load, generate, false, waker, None, recall);
    let mut parked = AxParked::default();
    loop {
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

fn read_meta(model_path: &Path) -> Result<(Hf, ChatConfig, Option<String>), String> {
    let dir = if model_path.is_file() {
        model_path.parent().unwrap_or(model_path)
    } else {
        model_path
    };
    let tokenizer = Hf::open_dir(dir).map_err(|e| e.to_string())?;
    let tok_cfg =
        fs::read_to_string(dir.join("tokenizer_config.json")).unwrap_or_else(|_| "{}".to_string());
    let cfg_text = fs::read_to_string(dir.join("config.json")).ok();
    let chat = ChatConfig {
        dir: dir.to_owned(),
        text: tok_cfg,
    };
    Ok((tokenizer, chat, cfg_text))
}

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
