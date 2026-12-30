//! CLI runner for Pure-OSS Qwen4-35B-A3B NVFP4 + DFlash2 on AX8860P.

#[cfg(feature = "ax8860")]
mod cli {
    use std::path::PathBuf;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;
    use tessera_ax8860::qwen4::bpe::Tokenizer;
    use tessera_ax8860::qwen4::dflash::DflashTap;
    use tessera_ax8860::qwen4::doorbell::ResidentKnobs;
    use tessera_ax8860::qwen4::gguf::GgufFile;
    use tessera_ax8860::qwen4::target::TargetModel;
    use tessera_gpukit::ax8860::Context;

    const BENCH_PROMPTS: &[&str] = &[
        "The capital of France is",
        "Write a Rust function to compute the nth Fibonacci number:",
        "Explain how speculative decoding accelerates transformer inference in one paragraph:",
    ];

    struct Args {
        model: PathBuf,
        drafter: Option<PathBuf>,
        cache_dir: Option<PathBuf>,
        prompts: Vec<String>,
        bench: bool,
        max_tokens: usize,
        threads: usize,
        proxy_layers: Option<usize>,
        tap: DflashTap,
        knobs: ResidentKnobs,
        dump_router: bool,
    }

    fn parse_args(raw: &[String]) -> Result<Args, String> {
        let mut a = Args {
            model: PathBuf::from("/data/qwen4/Qwen4-35B-A3B-NVFP4.gguf"),
            drafter: None,
            cache_dir: Some(PathBuf::from("/tmp/tessera-ax8860-cache")),
            prompts: Vec::new(),
            bench: false,
            max_tokens: 64,
            threads: 16,
            proxy_layers: None,
            tap: DflashTap::Mix,
            knobs: ResidentKnobs::default(),
            dump_router: false,
        };
        let mut i = 1usize;
        while i < raw.len() {
            let next = |idx: &mut usize, flag: &str| -> Result<&str, String> {
                *idx += 1;
                raw.get(*idx)
                    .map(String::as_str)
                    .ok_or_else(|| format!("{flag} requires value"))
            };
            match raw[i].as_str() {
                "--model" | "--gguf" => a.model = PathBuf::from(next(&mut i, "--model")?),
                "--drafter" | "--dflash" => {
                    a.drafter = Some(PathBuf::from(next(&mut i, "--drafter")?))
                }
                "--cache-dir" => a.cache_dir = Some(PathBuf::from(next(&mut i, "--cache-dir")?)),
                "--no-cache" => a.cache_dir = None,
                "--prompt" => a.prompts.push(next(&mut i, "--prompt")?.to_string()),
                "--bench" => a.bench = true,
                "--max-tokens" => {
                    a.max_tokens = next(&mut i, "--max-tokens")?
                        .parse()
                        .map_err(|_| "bad --max-tokens")?;
                }
                "--threads" => {
                    a.threads = next(&mut i, "--threads")?
                        .parse()
                        .map_err(|_| "bad --threads")?;
                }
                "--proxy-layers" => {
                    a.proxy_layers = Some(
                        next(&mut i, "--proxy-layers")?
                            .parse()
                            .map_err(|_| "bad --proxy-layers")?,
                    );
                }
                "--tap" => {
                    a.tap = match next(&mut i, "--tap")? {
                        "plain" => DflashTap::Plain,
                        "mix" => DflashTap::Mix,
                        _ => return Err("invalid --tap (plain|mix)".into()),
                    };
                }
                "--no-npu-step" => a.knobs.use_npu_step = false,
                "--dflash-all-lm-chunks" => a.knobs.dflash_all_lm_chunks = true,
                "--command-group" => {
                    a.knobs.command_group = Some(
                        next(&mut i, "--command-group")?
                            .parse()
                            .map_err(|_| "bad --command-group")?,
                    );
                }
                "--dump-router" => a.dump_router = true,
                "-h" | "--help" => {
                    return Err(
                        "usage: ax8860_qwen4 --model <gguf> [--drafter <gguf>] [--prompt <str>] [--bench] [--max-tokens N] [--threads N] [--cache-dir <dir>] [--dump-router]"
                            .into(),
                    );
                }
                other => return Err(format!("unknown option: {other}")),
            }
            i += 1;
        }
        if a.bench && a.prompts.is_empty() {
            a.prompts
                .extend(BENCH_PROMPTS.iter().map(|s| (*s).to_string()));
        } else if a.prompts.is_empty() {
            a.prompts.push(BENCH_PROMPTS[0].to_string());
        }
        Ok(a)
    }

    pub fn run() -> Result<(), String> {
        let raw: Vec<String> = std::env::args().collect();
        let args = parse_args(&raw)?;
        let t0 = Instant::now();
        let gguf = GgufFile::open(&args.model, true)?;
        let tok = Tokenizer::from_gguf(&gguf)?;
        let ctx = Context::new(0).map_err(|e| format!("AX8860P init: {e}"))?;
        let mut model = TargetModel::load(
            &ctx,
            &gguf,
            args.cache_dir,
            args.threads,
            args.proxy_layers,
            args.knobs,
            args.drafter.as_deref(),
            args.tap,
        )?;
        println!(
            "Startup + CMM load: {:.2}s (layers={}, threads={}, drafter={})",
            t0.elapsed().as_secs_f64(),
            model.cfg.num_layers,
            args.threads,
            model.has_drafter()
        );

        let stop = AtomicBool::new(false);
        let eos = [tok.eos_id];
        let (mut tot_pf_toks, mut tot_pf_ms, mut tot_dec_toks, mut tot_dec_ms) =
            (0usize, 0.0f64, 0usize, 0.0f64);

        for (pidx, prompt) in args.prompts.iter().enumerate() {
            let pids = tok.encode(prompt);
            println!(
                "\n=== Prompt #{} ({} tokens): {:?} ===",
                pidx + 1,
                pids.len(),
                prompt
            );
            let (gen_ids, pf_perf, dec_perf, df_perf, pf_ms, dec_ms) =
                model.generate(&gguf, &pids, args.max_tokens, &eos, &stop)?;
            let text = String::from_utf8_lossy(&tok.decode_bytes(&gen_ids)).into_owned();
            println!("Output: {prompt}{text}");
            let dec_toks = gen_ids.len().saturating_sub(1);
            let pf_tps = pids.len() as f64 * 1e3 / pf_ms.max(1e-6);
            let dec_tps = dec_toks as f64 * 1e3 / dec_ms.max(1e-6);
            println!(
                "Prefill: {pf_ms:.2} ms ({pf_tps:.1} tok/s, {} tok) | Decode: {dec_ms:.2} ms ({dec_tps:.2} tok/s, {dec_toks} tok)",
                pids.len()
            );
            df_perf.print_report(&format!("Prompt #{}", pidx + 1));
            pf_perf.print_report(&format!("Prompt #{} Prefill", pidx + 1), args.dump_router);
            dec_perf.print_report(&format!("Prompt #{} Decode", pidx + 1), args.dump_router);
            tot_pf_toks += pids.len();
            tot_pf_ms += pf_ms;
            tot_dec_toks += dec_toks;
            tot_dec_ms += dec_ms;
        }
        if args.prompts.len() > 1 {
            println!(
                "\n=== Suite Summary ({} prompts) === Prefill: {:.1} tok/s | Decode: {:.2} tok/s",
                args.prompts.len(),
                tot_pf_toks as f64 * 1e3 / tot_pf_ms.max(1e-6),
                tot_dec_toks as f64 * 1e3 / tot_dec_ms.max(1e-6),
            );
        }
        Ok(())
    }
}

fn main() -> std::process::ExitCode {
    #[cfg(feature = "ax8860")]
    match cli::run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ERROR: {e}");
            std::process::ExitCode::FAILURE
        }
    }
    #[cfg(not(feature = "ax8860"))]
    {
        eprintln!("Rebuild with `--features ax8860` to run on AX8860P hardware.");
        std::process::ExitCode::from(2)
    }
}
