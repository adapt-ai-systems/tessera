//! 4-chip TP=4 AX8860P GLM-5.3 NVFP4 runner. Supports three weight/transport.

#[cfg(feature = "ax8860")]
mod cli {
    use std::io::{BufReader, Cursor, Write};
    use std::net::TcpStream;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Instant;
    use tessera_ax8860::gpukit::Context;
    use tessera_ax8860_glm53::axcl::{DeviceWorkerChannel, UsrworkAllReduce};
    use tessera_ax8860_glm53::comm::TcpAllReduce;
    use tessera_ax8860_glm53::doorbell::{C2cExchangeFn, GLM53_HIDDEN};
    use tessera_ax8860_glm53::protocol::{
        MSG_READY, MSG_RESET, MSG_SHUTDOWN, MSG_STEP_REQ, MSG_STEP_RESP, append_log_file,
        encode_error, read_bytes, read_u8, read_u32, write_u8, write_u32,
    };
    use tessera_ax8860_glm53::runner::{EmbedProvider, Glm53Runner};
    use tessera_ax8860_glm53::st::StDir;
    use tessera_ax8860_glm53::weights::{Glm53Config, Glm53Weights};

    struct Args {
        weights: String,
        comm_mode: String,
        rank: usize,
        world_size: usize,
        coord: String,
        cache_dir: Option<PathBuf>,
        token_ids: Vec<u32>,
        max_tokens: usize,
        max_seq: usize,
        threads: usize,
        max_layers: Option<usize>,
    }

    fn parse_args(raw: &[String]) -> Result<Args, String> {
        let mut a = Args {
            weights: String::from("usrwork"),
            comm_mode: String::from("c2c"),
            rank: 0,
            world_size: 4,
            coord: String::from("127.0.0.1:19877"),
            cache_dir: Some(PathBuf::from("/tmp/tessera-glm53-cache")),
            token_ids: vec![154_820],
            max_tokens: 32,
            max_seq: 4096,
            threads: 8,
            max_layers: None,
        };
        let mut i = 1usize;
        while i < raw.len() {
            let next = |idx: &mut usize, fl: &str| -> Result<&str, String> {
                *idx += 1;
                raw.get(*idx)
                    .map(String::as_str)
                    .ok_or_else(|| format!("{fl} requires value"))
            };
            match raw[i].as_str() {
                "--weights" | "--model" => a.weights = next(&mut i, "--weights")?.to_string(),
                "--comm" => a.comm_mode = next(&mut i, "--comm")?.to_string(),
                "--rank" => a.rank = next(&mut i, "--rank")?.parse().map_err(|_| "bad --rank")?,
                "--world-size" => {
                    a.world_size = next(&mut i, "--world-size")?
                        .parse()
                        .map_err(|_| "bad --world-size")?;
                }
                "--coord" => a.coord = next(&mut i, "--coord")?.to_string(),
                "--cache-dir" => a.cache_dir = Some(PathBuf::from(next(&mut i, "--cache-dir")?)),
                "--no-cache" => a.cache_dir = None,
                "--tokens" => {
                    let s = next(&mut i, "--tokens")?;
                    a.token_ids.clear();
                    for tok in s.split(',') {
                        if !tok.is_empty() {
                            a.token_ids
                                .push(tok.trim().parse().map_err(|_| "bad --tokens")?);
                        }
                    }
                }
                "--max-tokens" => {
                    a.max_tokens = next(&mut i, "--max-tokens")?
                        .parse()
                        .map_err(|_| "bad --max-tokens")?;
                }
                "--max-seq" => {
                    a.max_seq = next(&mut i, "--max-seq")?
                        .parse()
                        .map_err(|_| "bad --max-seq")?;
                }
                "--threads" => {
                    a.threads = next(&mut i, "--threads")?
                        .parse()
                        .map_err(|_| "bad --threads")?;
                }
                "--max-layers" => {
                    a.max_layers = Some(
                        next(&mut i, "--max-layers")?
                            .parse()
                            .map_err(|_| "bad --max-layers")?,
                    );
                }
                "-h" | "--help" => {
                    return Err(
                        "usage: ax8860_glm53 --weights <usrwork|tcp://host:port|dir> [--comm host|c2c] --rank <0..3> [--max-layers N] [--tokens 154820] [--max-tokens 32]"
                            .into(),
                    );
                }
                other => return Err(format!("unknown option: {other}")),
            }
            i += 1;
        }
        Ok(a)
    }

    fn run_usrwork(args: &Args) -> Result<(), String> {
        let ch = Arc::new(DeviceWorkerChannel::open()?);
        let res = run_usrwork_inner(&ch, args);
        if let Err(ref e) = res {
            append_log_file(
                "/tmp/glm53_worker_err.txt",
                &format!("[rank {}] {e}", args.rank),
            );
            let _ = ch.send_framed(&encode_error(e));
        }
        res
    }

    fn run_usrwork_inner(ch: &Arc<DeviceWorkerChannel>, args: &Args) -> Result<(), String> {
        let ctx = Context::new(0).map_err(|e| format!("AX8860P init: {e}"))?;
        let weights = Glm53Weights::load_from_usrwork(ch, args.max_layers)?;
        let use_c2c = args.comm_mode == "c2c";
        let comm = UsrworkAllReduce::new(args.rank, args.world_size, Arc::clone(ch));
        let ch_ex = Arc::clone(ch);
        let world = args.world_size;
        let c2c_ex: Option<C2cExchangeFn<'_>> = use_c2c.then(|| {
            Box::new(move |ep| ch_ex.exchange_c2c_rank_info(world, ep)) as C2cExchangeFn<'_>
        });
        let mut runner = Glm53Runner::new_with_c2c(
            &ctx,
            weights,
            EmbedProvider::CallerProvided,
            comm,
            args.cache_dir.clone(),
            args.max_seq,
            args.threads,
            c2c_ex,
        )?;
        ch.send_framed(&[MSG_READY])?;
        loop {
            let pkt = ch.recv_framed()?;
            let mut cur = Cursor::new(&pkt[..]);
            match read_u8(&mut cur)? {
                MSG_STEP_REQ => {
                    let pos = read_u32(&mut cur)? as usize;
                    let raw = read_bytes(&mut cur)?;
                    if raw.len() != GLM53_HIDDEN * 2 {
                        return Err(format!("usrwork step embed len {}", raw.len()));
                    }
                    let mut emb = vec![0u16; GLM53_HIDDEN];
                    for (i, slot) in emb.iter_mut().enumerate() {
                        *slot = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
                    }
                    let next_tok = runner.step_embed(&emb, pos)?;
                    let mut resp = Vec::with_capacity(5);
                    write_u8(&mut resp, MSG_STEP_RESP)?;
                    write_u32(&mut resp, next_tok)?;
                    ch.send_framed(&resp)?;
                }
                MSG_RESET => {
                    runner.reset();
                    ch.send_framed(&[MSG_RESET])?;
                }
                MSG_SHUTDOWN => {
                    drop(runner);
                    let _ = ch.send_framed(&[MSG_SHUTDOWN]);
                    break;
                }
                other => return Err(format!("usrwork: unexpected step opcode {other}")),
            }
        }
        Ok(())
    }

    pub fn run() -> Result<(), String> {
        let raw: Vec<String> = std::env::args().collect();
        let args = parse_args(&raw)?;
        if args.weights == "usrwork" {
            return run_usrwork(&args);
        }
        if args.token_ids.is_empty() {
            return Err("at least one input token ID required".into());
        }
        let t0 = Instant::now();
        let comm = TcpAllReduce::connect(args.rank, args.world_size, &args.coord)?;
        let ctx = Context::new(0).map_err(|e| format!("AX8860P init: {e}"))?;

        let (weights, embed) = if let Some(addr) = args.weights.strip_prefix("tcp://") {
            let mut stream = loop {
                match TcpStream::connect(addr) {
                    Ok(s) => break s,
                    Err(_) => std::thread::sleep(std::time::Duration::from_millis(50)),
                }
            };
            let _ = stream.set_nodelay(true);
            write_u32(&mut stream, args.rank as u32)?;
            stream.flush().map_err(|e| e.to_string())?;
            let mut rd = BufReader::with_capacity(1 << 20, stream);
            let w = Glm53Weights::load_from_stream(&ctx, &mut rd, args.max_layers)?;
            (w, EmbedProvider::Tcp(rd.into_inner()))
        } else {
            let dir = Path::new(&args.weights);
            let cfg_txt = std::fs::read_to_string(dir.join("config.json"))
                .map_err(|e| format!("read config.json: {e}"))?;
            let mut cfg = Glm53Config::from_json(&cfg_txt)?;
            if let Some(lim) = args.max_layers {
                cfg.n_layers = cfg.n_layers.min(lim);
            }
            let st = StDir::open(dir)?;
            let w = Glm53Weights::load_local(&ctx, &st, cfg, args.rank, args.world_size)?;
            (w, EmbedProvider::Local(st))
        };

        let mut runner = Glm53Runner::new(
            &ctx,
            weights,
            embed,
            comm,
            args.cache_dir,
            args.max_seq,
            args.threads,
        )?;
        if args.rank == 0 {
            println!(
                "GLM-5.3 loaded in {:.2}s (layers={}, world={}, threads={})",
                t0.elapsed().as_secs_f64(),
                runner.cfg.n_layers,
                args.world_size,
                args.threads
            );
        }
        let t_pf = Instant::now();
        let mut next_tok = args.token_ids[0];
        let mut pos = 0usize;
        for &tid in &args.token_ids {
            next_tok = runner.step_token(tid, pos)?;
            pos += 1;
        }
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;
        let mut out_ids = vec![next_tok];
        let t_dec = Instant::now();
        for _ in 1..args.max_tokens {
            if runner.cfg.is_eos(next_tok) {
                break;
            }
            next_tok = runner.step_token(next_tok, pos)?;
            pos += 1;
            out_ids.push(next_tok);
        }
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        if args.rank == 0 {
            let dec_n = out_ids.len().saturating_sub(1);
            println!(
                "Generated IDs: {out_ids:?}\nPrefill: {pf_ms:.1} ms ({} tok) | Decode: {dec_ms:.1} ms ({:.2} tok/s, {dec_n} tok)",
                args.token_ids.len(),
                dec_n as f64 * 1e3 / dec_ms.max(1e-6)
            );
        }
        Ok(())
    }
}

fn main() -> Result<(), String> {
    #[cfg(feature = "ax8860")]
    {
        cli::run()
    }
    #[cfg(not(feature = "ax8860"))]
    {
        Err("rebuild with --features ax8860".into())
    }
}
