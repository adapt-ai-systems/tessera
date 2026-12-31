//! Host-side 4-chip MaixBlade DeepSeek-V4.1-Flash HDMA + C2C/UserWorker launcher.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tessera_ax8860_ds41::http_srv::serve_openai;
use tessera_ax8860_ds41::tok::HfBpe;
use tessera_ax8860_ds41::tune::Ds41Tune;
use tessera_ax8860_ds41::turbo_host::{Ds41TurboCluster, TurboHostCfg};
use tessera_ax8860_ds41::turbo_proto::{COMM_C2C, COMM_HOST_INPROC};

fn run() -> Result<(), String> {
    let raw: Vec<String> = std::env::args().collect();
    let mut cfg = TurboHostCfg {
        model_dir: PathBuf::from("/home/higo/models/DeepSeek-V4.1-Flash-NVFP4"),
        worker_bin: String::from("/tmp/ax8860_ds41_worker"),
        lib_path: None,
        devices: None,
        max_batch: 8,
        max_seq: 4096,
        max_layers: None,
        bos_guard: false,
        comm_mode: COMM_C2C,
        c2c_channels: 1,
        require_1hop: false,
        debug_layer0: false,
        profile: false,
        mtp: false,
        mtp_steps: 3,
        worker_threads: 12,
        cache_dir: String::from("/tmp/tessera-ds41-cache"),
        tune: Ds41Tune::default(),
    };
    let mut tokens: Vec<u32> = vec![0];
    let mut prompt_text: Option<String> = None;
    let mut batch: usize = 1;
    let mut max_tokens: usize = 32;
    let mut serve_addr: Option<String> = None;

    let mut i = 1usize;
    while i < raw.len() {
        let next = |idx: &mut usize, fl: &str| -> Result<&str, String> {
            *idx += 1;
            raw.get(*idx)
                .map(String::as_str)
                .ok_or_else(|| format!("{fl} requires value"))
        };
        match raw[i].as_str() {
            "--model" => cfg.model_dir = PathBuf::from(next(&mut i, "--model")?),
            "--worker" => cfg.worker_bin = next(&mut i, "--worker")?.to_string(),
            "--lib" => cfg.lib_path = Some(next(&mut i, "--lib")?.to_string()),
            "--devices" => {
                let s = next(&mut i, "--devices")?;
                let mut devs = Vec::new();
                for part in s.split(',') {
                    if !part.is_empty() {
                        devs.push(part.trim().parse().map_err(|_| "bad --devices")?);
                    }
                }
                cfg.devices = Some(devs);
            }
            "--comm" => {
                cfg.comm_mode = match next(&mut i, "--comm")? {
                    "c2c" => COMM_C2C,
                    "host-inproc" => COMM_HOST_INPROC,
                    other => return Err(format!("invalid --comm `{other}` (use c2c|host-inproc)")),
                };
            }
            "--c2c-channels" => {
                cfg.c2c_channels = next(&mut i, "--c2c-channels")?
                    .parse::<u8>()
                    .map_err(|_| "bad --c2c-channels")?
                    .clamp(1, 2);
            }
            "--require-1hop" => cfg.require_1hop = true,
            "--batch" => {
                batch = next(&mut i, "--batch")?
                    .parse()
                    .map_err(|_| "bad --batch")?;
            }
            "--max-batch" => {
                cfg.max_batch = next(&mut i, "--max-batch")?
                    .parse()
                    .map_err(|_| "bad --max-batch")?;
            }
            "--max-seq" => {
                cfg.max_seq = next(&mut i, "--max-seq")?
                    .parse()
                    .map_err(|_| "bad --max-seq")?;
            }
            "--max-layers" => {
                cfg.max_layers = Some(
                    next(&mut i, "--max-layers")?
                        .parse()
                        .map_err(|_| "bad --max-layers")?,
                );
            }
            "--threads" => {
                cfg.worker_threads = next(&mut i, "--threads")?
                    .parse()
                    .map_err(|_| "bad --threads")?;
            }
            "--cache-dir" => cfg.cache_dir = next(&mut i, "--cache-dir")?.to_string(),
            "--bos-guard" => cfg.bos_guard = true,
            "--no-bos-guard" => cfg.bos_guard = false,
            "--debug-layer0" => cfg.debug_layer0 = true,
            "--profile" => cfg.profile = true,
            "--mtp" => cfg.mtp = true,
            "--no-mtp" => cfg.mtp = false,
            "--tokens" => {
                let s = next(&mut i, "--tokens")?;
                tokens.clear();
                for part in s.split(',') {
                    if !part.is_empty() {
                        tokens.push(part.trim().parse().map_err(|_| "bad --tokens")?);
                    }
                }
            }
            "--prompt" => prompt_text = Some(next(&mut i, "--prompt")?.to_string()),
            "--max-tokens" => {
                max_tokens = next(&mut i, "--max-tokens")?
                    .parse()
                    .map_err(|_| "bad --max-tokens")?;
            }
            "--serve" => serve_addr = Some(next(&mut i, "--serve")?.to_string()),
            "-h" | "--help" => {
                return Err(
                    "usage: ax8860_ds41_turbo_host --model <dir> --worker /tmp/ax8860_ds41_worker [--comm c2c|host-inproc] [--batch 1|4|8] [--max-batch 8] [--tokens 0,1234] [--max-tokens 32] [--max-layers N] [--serve 127.0.0.1:18081]"
                        .into(),
                );
            }
            other => return Err(format!("unknown option: {other}")),
        }
        i += 1;
    }

    if serve_addr.is_none() {
        cfg.max_batch = cfg.max_batch.max(batch);
    }
    let mut cluster = Ds41TurboCluster::start(&cfg)?;

    if let Some(addr) = serve_addr {
        let tok = Arc::new(HfBpe::from_file(&cfg.model_dir.join("tokenizer.json"))?);
        return serve_openai(&addr, cluster, tok);
    }

    let tok_opt = HfBpe::from_file(&cfg.model_dir.join("tokenizer.json")).ok();
    if let (Some(p), Some(t)) = (prompt_text.as_deref(), tok_opt.as_ref()) {
        tokens = t.encode(p, true);
    }
    if tokens.is_empty() {
        return Err("at least one prompt token is required".into());
    }

    let t_pf = Instant::now();
    let mut next_toks = vec![tokens[0]; batch];
    let mut pos = 0usize;
    for &tid in &tokens {
        let entries: Vec<(usize, u32, usize)> = (0..batch).map(|b| (b, tid, pos)).collect();
        next_toks = cluster.step_batch(&entries)?;
        pos += 1;
    }
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;

    let mut out_ids: Vec<Vec<u32>> = next_toks.iter().map(|&t| vec![t]).collect();
    let t_dec = Instant::now();
    let mut mtp_cycles = 0usize;
    let mut mtp_accepted = 0usize;
    if batch == 1 && cluster.has_mtp() {
        let mut seed_tok = next_toks[0];
        while out_ids[0].len() < max_tokens && seed_tok != cluster.eos_token_id() {
            let (emitted, n_acc, nxt) = cluster.step_spec_decode(0, seed_tok, pos)?;
            mtp_cycles += 1;
            mtp_accepted += n_acc;
            pos += n_acc + 1;
            for tok in emitted {
                out_ids[0].push(tok);
                if out_ids[0].len() >= max_tokens || tok == cluster.eos_token_id() {
                    break;
                }
            }
            seed_tok = nxt;
        }
    } else {
        for _ in 1..max_tokens {
            if next_toks.iter().all(|&t| t == cluster.eos_token_id()) {
                break;
            }
            let entries: Vec<(usize, u32, usize)> =
                (0..batch).map(|b| (b, next_toks[b], pos)).collect();
            next_toks = cluster.step_batch(&entries)?;
            pos += 1;
            for b in 0..batch {
                out_ids[b].push(next_toks[b]);
            }
        }
    }
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
    let dec_steps = out_ids[0].len().saturating_sub(1);
    let agg_tps = (dec_steps * batch) as f64 * 1e3 / dec_ms.max(1e-6);
    let per_user = dec_steps as f64 * 1e3 / dec_ms.max(1e-6);
    println!(
        "HDMA+Worker load: {:.2}s | batch={batch} | layers={} | mtp={}",
        cluster.load_s,
        cluster.n_layers(),
        cluster.has_mtp()
    );
    println!("Slot 0 IDs: {:?}", out_ids[0]);
    if let Some(t) = tok_opt.as_ref() {
        println!("Slot 0 text: {:?}", t.decode(&out_ids[0]));
    }
    if mtp_cycles > 0 {
        println!(
            "Prefill: {pf_ms:.1} ms ({}x{} tok) | Decode: {dec_ms:.1} ms ({per_user:.2} tok/s | {dec_steps} tok in {mtp_cycles} MTP cycles, avg_accept={:.2} drafts/cycle, {:.2} tok/cycle)",
            batch,
            tokens.len(),
            mtp_accepted as f64 / mtp_cycles as f64,
            dec_steps as f64 / mtp_cycles as f64,
        );
    } else {
        println!(
            "Prefill: {pf_ms:.1} ms ({}x{} tok) | Decode: {dec_ms:.1} ms ({per_user:.2} tok/s/user | {agg_tps:.2} tok/s agg, {dec_steps} steps)",
            batch,
            tokens.len(),
        );
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ERROR: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
