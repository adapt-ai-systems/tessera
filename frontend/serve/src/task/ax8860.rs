//! AX8860P 4-chip C2C serving loop wired into `tessera-serve`.

use super::generate::seated;
use super::intake::Waker;
use super::{Load, phase};
use std::time::Instant;
use tessera_engine::note;
use tessera_engine::turns::Turn;
use tessera_engine::{AxBatch, AxConfig, AxEngine, AxParked, Fair, Settings, resolve_ax_worker};
use tessera_tasks::{Generate, Steer};

/// Loads DeepSeek-V4.1-Flash on 4-chip AX8860P and serves requests.
pub(super) fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let recall = crate::recall::open(load, &settings)?;
    let meta = phase(&o.progress, "read metadata", |_| {
        tessera_bundle::load_meta(&o.model, &o.config).map_err(|e| e.to_string())
    })?;
    let chat = tessera_tasks::open_chat(
        Some(&meta.chat),
        o.default_effort.as_deref(),
        o.default_thinking_budget,
        &meta.tokenizer,
    )?;
    let max_batch = if o.slots_explicit {
        o.slots.clamp(1, 8)
    } else {
        8
    };
    let ax_cfg = AxConfig {
        model_dir: o.model.clone(),
        worker_bin: resolve_ax_worker(load.given("--ax8860-worker")),
        max_batch,
        max_seq: o.max_model_len.max(64),
        max_layers: o.config.layer_limit(),
        c2c_channels: load.count("--ax8860-c2c-channels", 2).clamp(1, 2) as u8,
        mtp: load.on("--ax8860-mtp"),
        profile: settings.profile.is_some(),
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
