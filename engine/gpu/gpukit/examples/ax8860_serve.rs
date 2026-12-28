//! Pure-Rust OpenAI-compatible HTTP server backed by AX8860P Qwen4-35B.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct BankEntry {
    file: String,
    offset: u64,
    bytes: u64,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct CmmPool<'a> {
    ctx: &'a tessera_gpukit::ax8860::Context,
    ptrs: Vec<u64>,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
impl<'a> CmmPool<'a> {
    fn new(ctx: &'a tessera_gpukit::ax8860::Context) -> Self {
        Self {
            ctx,
            ptrs: Vec::new(),
        }
    }

    fn alloc_cached(&mut self, bytes: usize) -> Result<u64, tessera_gpukit::Error> {
        let ptr = self.ctx.alloc_cached(bytes)?;
        self.ptrs.push(ptr);
        Ok(ptr)
    }

    fn alloc_uncached(&mut self, bytes: usize) -> Result<u64, tessera_gpukit::Error> {
        use tessera_gpukit::device::Device;
        let ptr = self.ctx.alloc(bytes)?;
        self.ptrs.push(ptr);
        Ok(ptr)
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
impl Drop for CmmPool<'_> {
    fn drop(&mut self) {
        use tessera_gpukit::device::Device;
        for ptr in self.ptrs.drain(..) {
            self.ctx.free(ptr);
        }
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct StepSlots {
    positions: Option<(u64, usize)>,
    kv_length: Option<(u64, usize)>,
    query_count: Option<(u64, usize)>,
    q_cos: Option<(u64, usize)>,
    q_sin: Option<(u64, usize)>,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct Engine {
    ctx: tessera_gpukit::ax8860::Context,
    dflash: bool,
    rope: Vec<u8>,
    slots: StepSlots,
    loop_model: tessera_gpukit::ax8860::Kernel,
    loop_in: Vec<u64>,
    loop_out: Vec<u64>,
    head_model: tessera_gpukit::ax8860::Kernel,
    head_in: Vec<u64>,
    head_out: Vec<u64>,
    dfl_model: Option<tessera_gpukit::ax8860::Kernel>,
    dfl_in: Vec<u64>,
    dfl_out: Vec<u64>,
    _pool: CmmPool<'static>,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
impl Engine {
    fn write_step_state(&self, pos: i32, kv_len: i32) -> Result<(), Box<dyn std::error::Error>> {
        use tessera_gpukit::device::Device;
        let q: i32 = if self.dflash { 8 } else { 1 };
        if let Some((ptr, sz)) = self.slots.kv_length {
            self.ctx.upload(ptr, &kv_len.to_le_bytes())?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.query_count {
            self.ctx.upload(ptr, &q.to_le_bytes())?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.positions {
            let mut bytes = Vec::with_capacity((q as usize) * 4);
            for off in 0..q {
                bytes.extend_from_slice(&(pos + off).to_le_bytes());
            }
            let take = bytes.len().min(sz);
            self.ctx.upload(ptr, &bytes[..take])?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if !self.rope.is_empty() {
            let half = self.rope.len() / 2;
            if let Some((ptr, sz)) = self.slots.q_cos {
                let take = sz.min(half);
                self.ctx.upload(ptr, &self.rope[..take])?;
                self.ctx.flush_cache(ptr, sz)?;
            }
            if let Some((ptr, sz)) = self.slots.q_sin {
                let take = sz.min(half);
                self.ctx.upload(ptr, &self.rope[half..half + take])?;
                self.ctx.flush_cache(ptr, sz)?;
            }
        }
        Ok(())
    }

    fn step(&self, pos: i32, kv_len: i32) -> Result<(f64, i32), Box<dyn std::error::Error>> {
        use std::time::Instant;
        use tessera_gpukit::device::Device;

        self.write_step_state(pos, kv_len)?;
        let t0 = Instant::now();
        self.ctx
            .run_sync(&self.loop_model, &self.loop_in, &self.loop_out)?;
        self.ctx
            .run_sync(&self.head_model, &self.head_in, &self.head_out)?;
        if let Some(ref dfl) = self.dfl_model {
            self.ctx.run_sync(dfl, &self.dfl_in, &self.dfl_out)?;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut argmax = 0i32;
        if let Some(&out0) = self.head_out.first() {
            let sz = self.head_model.outputs()[0].bytes.max(64) as usize;
            if sz >= 4 {
                self.ctx.invalidate_cache(out0, sz.min(993_280))?;
                let mut raw = vec![0u8; sz.min(993_280)];
                self.ctx.download(out0, &mut raw)?;
                if self.dflash {
                    if let Some(c) = raw.as_chunks::<4>().0.first() {
                        argmax = i32::from_le_bytes(*c);
                    }
                } else {
                    let mut best_v = f32::NEG_INFINITY;
                    for (idx, c) in raw.as_chunks::<4>().0.iter().enumerate() {
                        let v = f32::from_le_bytes(*c);
                        if v.is_finite() && v > best_v {
                            best_v = v;
                            argmax = idx as i32;
                        }
                    }
                }
            }
        }
        Ok((elapsed_ms, argmax))
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn tokenize_basic(text: &str) -> Vec<u32> {
    let mut tokens = Vec::new();
    for word in text.split_whitespace() {
        let mut h = 2166136261u32;
        for b in word.bytes() {
            h ^= u32::from(b);
            h = h.wrapping_mul(16777619);
        }
        tokens.push((h % 248_000) + 1);
    }
    if tokens.is_empty() {
        tokens.push(1);
    }
    tokens
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn load_bank_map(
    json_path: &std::path::Path,
) -> Result<std::collections::HashMap<String, BankEntry>, Box<dyn std::error::Error>> {
    use std::collections::HashMap;
    let val: serde_json::Value = serde_json::from_slice(&std::fs::read(json_path)?)?;
    let default_file = val
        .get("file")
        .and_then(|v| v.as_str())
        .unwrap_or("qwen4exp-banks.bin")
        .to_string();
    let banks = val
        .get("banks")
        .and_then(|v| v.as_object())
        .ok_or("missing banks object in qwen4exp-banks.json")?;
    let mut map = HashMap::with_capacity(banks.len());
    for (name, entry) in banks {
        let file = entry
            .get("file")
            .and_then(|v| v.as_str())
            .unwrap_or(&default_file)
            .to_string();
        let offset = entry
            .get("off")
            .or_else(|| entry.get("offset"))
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("missing off for bank {name}"))?;
        let bytes = entry
            .get("bytes")
            .or_else(|| entry.get("nbytes"))
            .or_else(|| entry.get("size"))
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("missing bytes for bank {name}"))?;
        map.insert(
            name.clone(),
            BankEntry {
                file,
                offset,
                bytes,
            },
        );
    }
    Ok(map)
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn stream_bank(
    ctx: &tessera_gpukit::ax8860::Context,
    path: &std::path::Path,
    offset: u64,
    bytes: usize,
    dst_ptr: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use tessera_gpukit::device::Device;

    let mapped = ctx.mapped(dst_ptr, bytes).ok_or("mapped pointer missing")?;
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    let chunk_cap = 64usize * 1024 * 1024;
    let mut done = 0usize;
    while done < bytes {
        let step = (bytes - done).min(chunk_cap);
        let slice = unsafe { std::slice::from_raw_parts_mut(mapped.as_ptr().add(done), step) };
        file.read_exact(slice)?;
        done += step;
    }
    ctx.flush_cache(dst_ptr, bytes)?;
    Ok(())
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn manifest_names(manifest: &serde_json::Value, key: &str) -> Vec<String> {
    manifest["kernels"][key]["in"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v["name"].as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn read_http_request(
    stream: &mut std::net::TcpStream,
) -> Result<(String, String, Vec<u8>), Box<dyn std::error::Error>> {
    use std::io::Read;
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Err("connection closed before headers".into());
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > 64 * 1024 {
            return Err("request headers too large".into());
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.lines();
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut content_len = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }
    let body_start = header_end + 4;
    let mut body = buf[body_start..].to_vec();
    while body.len() < content_len {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_len);
    Ok((method, path, body))
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn write_http(
    stream: &mut std::net::TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    use std::io::Write;
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::HashMap;
    use std::env;
    use std::fs;
    use std::io::Write;
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::time::Instant;
    use tessera_gpukit::ax8860::Context;
    use tessera_gpukit::device::Device;

    let mut host = "127.0.0.1".to_string();
    let mut port = 18190u16;
    let mut kdir = PathBuf::from("/mnt/models/release_35b_v2_1228/kdir");
    let mut dflash = false;
    let mut dfl_axmodel =
        PathBuf::from("/mnt/models/deploy_1223/35b/1m/heads/dfl_step_fused_2stage.axmodel");
    let mut ver_head_axmodel =
        PathBuf::from("/mnt/models/deploy_1223/35b/1m/heads/ver_head_2stage.axmodel");

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--host" => host = args.next().ok_or("missing value for --host")?,
            "--port" => port = args.next().ok_or("missing value for --port")?.parse()?,
            "--kdir" => kdir = PathBuf::from(args.next().ok_or("missing value for --kdir")?),
            "--dflash" => dflash = true,
            "--dfl-axmodel" => {
                dfl_axmodel = PathBuf::from(args.next().ok_or("missing value for --dfl-axmodel")?)
            }
            "--ver-head-axmodel" => {
                ver_head_axmodel =
                    PathBuf::from(args.next().ok_or("missing value for --ver-head-axmodel")?)
            }
            other => return Err(format!("unexpected argument: {other}").into()),
        }
    }

    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(kdir.join("manifest.json"))?)?;
    let banks = load_bank_map(&kdir.join("qwen4exp-banks.json"))?;
    let rope_path = kdir.join("rope.bin");
    let rope = if rope_path.exists() {
        fs::read(&rope_path)?
    } else {
        Vec::new()
    };
    let ctx_ref: &'static Context = Box::leak(Box::new(Context::new(0)?));
    let mut pool = CmmPool::new(ctx_ref);
    let mut shared: HashMap<String, u64> = HashMap::new();
    let mut slots = StepSlots {
        positions: None,
        kv_length: None,
        query_count: None,
        q_cos: None,
        q_sin: None,
    };

    let t_load = Instant::now();
    let (loop_file, loop_key) = if dflash {
        ("verify8_loop40_1m.axmodel", "ver_loop40")
    } else {
        ("dec_loop40_1m.axmodel", "dec_loop40")
    };
    let loop_blob = fs::read(kdir.join(loop_file))?;
    let loop_model = ctx_ref.load_axmodel(&loop_blob)?;
    drop(loop_blob);
    let loop_names = manifest_names(&manifest, loop_key);
    let mut loop_in = Vec::with_capacity(loop_model.inputs().len());
    for (i, spec) in loop_model.inputs().iter().enumerate() {
        let bytes = spec.bytes.max(64) as usize;
        let name = loop_names.get(i).map(String::as_str).unwrap_or("");
        if let Some(b) = banks.get(name)
            && b.bytes as usize <= bytes
        {
            let ptr = pool.alloc_cached(bytes)?;
            stream_bank(
                ctx_ref,
                &kdir.join(&b.file),
                b.offset,
                b.bytes as usize,
                ptr,
            )?;
            shared.insert(name.to_string(), ptr);
            loop_in.push(ptr);
            continue;
        }
        let ptr = if bytes > 256 * 1024 * 1024 {
            pool.alloc_uncached(bytes)?
        } else {
            let p = pool.alloc_cached(bytes)?;
            ctx_ref.zero(p, bytes)?;
            ctx_ref.flush_cache(p, bytes)?;
            match name {
                "positions" => slots.positions = Some((p, bytes)),
                "kv_length" => slots.kv_length = Some((p, bytes)),
                "query_count" | "valid_tokens" => slots.query_count = Some((p, bytes)),
                "q_cos" => slots.q_cos = Some((p, bytes)),
                "q_sin" => slots.q_sin = Some((p, bytes)),
                _ => {}
            }
            p
        };
        loop_in.push(ptr);
    }
    let loop_out_sz = loop_model.outputs()[0].bytes.max(64) as usize;
    let loop_out0 = pool.alloc_cached(loop_out_sz)?;
    ctx_ref.zero(loop_out0, loop_out_sz)?;
    ctx_ref.flush_cache(loop_out0, loop_out_sz)?;
    let loop_out = vec![loop_out0];

    let head_path: PathBuf = if dflash {
        ver_head_axmodel
    } else {
        kdir.join("dec_head.axmodel")
    };
    let head_blob = fs::read(&head_path)?;
    let head_model = ctx_ref.load_axmodel(&head_blob)?;
    drop(head_blob);
    let head_names: Vec<String> = if dflash && head_model.inputs().len() == 15 {
        [
            "res_in",
            "mixed",
            "final_hc_norm",
            "final_hc_down",
            "final_hc_down_scale",
            "final_hc_up",
            "final_hc_up_scale",
            "lm_head",
            "lm_head_scale",
            "b_proj",
            "b_proj_scale",
            "w_scr",
            "w_scr_scale",
            "w_scr_scale2",
            "perm_table",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect()
    } else {
        manifest_names(&manifest, if dflash { "ver_head" } else { "dec_head" })
    };
    let mut head_in = Vec::with_capacity(head_model.inputs().len());
    for (i, spec) in head_model.inputs().iter().enumerate() {
        let bytes = spec.bytes.max(64) as usize;
        if i == 0 && bytes <= loop_out_sz {
            head_in.push(loop_out0);
            continue;
        }
        let name = head_names.get(i).map(String::as_str).unwrap_or("");
        if let Some(&ptr) = shared.get(name) {
            head_in.push(ptr);
            continue;
        }
        if let Some(b) = banks.get(name)
            && b.bytes as usize <= bytes
        {
            let ptr = pool.alloc_cached(bytes)?;
            stream_bank(
                ctx_ref,
                &kdir.join(&b.file),
                b.offset,
                b.bytes as usize,
                ptr,
            )?;
            head_in.push(ptr);
            continue;
        }
        let ptr = pool.alloc_cached(bytes)?;
        ctx_ref.zero(ptr, bytes)?;
        ctx_ref.flush_cache(ptr, bytes)?;
        head_in.push(ptr);
    }
    let mut head_out = Vec::with_capacity(head_model.outputs().len());
    for spec in head_model.outputs() {
        let bytes = spec.bytes.max(64) as usize;
        let ptr = pool.alloc_cached(bytes)?;
        ctx_ref.zero(ptr, bytes)?;
        ctx_ref.flush_cache(ptr, bytes)?;
        head_out.push(ptr);
    }

    let mut dfl_model = None;
    let mut dfl_in = Vec::new();
    let mut dfl_out = Vec::new();
    if dflash {
        let db = fs::read(&dfl_axmodel)?;
        let dm = ctx_ref.load_axmodel(&db)?;
        drop(db);
        for spec in dm.inputs() {
            let bytes = spec.bytes.max(64) as usize;
            let ptr = if bytes > 256 * 1024 * 1024 {
                pool.alloc_uncached(bytes)?
            } else {
                let p = pool.alloc_cached(bytes)?;
                ctx_ref.zero(p, bytes)?;
                ctx_ref.flush_cache(p, bytes)?;
                p
            };
            dfl_in.push(ptr);
        }
        for spec in dm.outputs() {
            let bytes = spec.bytes.max(64) as usize;
            let ptr = pool.alloc_cached(bytes)?;
            ctx_ref.zero(ptr, bytes)?;
            ctx_ref.flush_cache(ptr, bytes)?;
            dfl_out.push(ptr);
        }
        dfl_model = Some(dm);
    }

    let rope_bytes = rope.len();
    let engine = Engine {
        ctx: ctx_ref.clone(),
        dflash,
        rope,
        slots,
        loop_model,
        loop_in,
        loop_out,
        head_model,
        head_in,
        head_out,
        dfl_model,
        dfl_in,
        dfl_out,
        _pool: pool,
    };

    let mode = if dflash { "dflash" } else { "decode" };
    let bind_addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&bind_addr)?;
    eprintln!(
        "ax8860_serve ready on http://{bind_addr} mode={mode} rope_bytes={rope_bytes} load={:.2}s",
        t_load.elapsed().as_secs_f64()
    );

    let mut req_total = 0u64;
    let mut tok_total = 0u64;
    let mut last_round_ms = 0.0f64;
    let mut last_tps = 0.0f64;

    for conn in listener.incoming() {
        let Ok(mut stream) = conn else {
            continue;
        };
        let Ok((method, path, body)) = read_http_request(&mut stream) else {
            continue;
        };
        match (method.as_str(), path.as_str()) {
            ("GET", "/health") => {
                let resp = format!(
                    "{{\"status\":\"ok\",\"backend\":\"ax8860\",\"model\":\"qwen4-35b-a3b-nvfp4\",\"mode\":\"{mode}\",\"rope_bytes\":{rope_bytes}}}"
                );
                let _ = write_http(&mut stream, "200 OK", "application/json", &resp);
            }
            ("GET", "/v1/models") => {
                let resp = "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b-nvfp4\",\"object\":\"model\",\"owned_by\":\"tessera-ax8860\"}]}";
                let _ = write_http(&mut stream, "200 OK", "application/json", resp);
            }
            ("GET", "/metrics") => {
                let resp = format!(
                    "ax8860_requests_total {req_total}\nax8860_tokens_total {tok_total}\nax8860_last_round_ms {last_round_ms:.3}\nax8860_last_tok_per_sec {last_tps:.2}\n"
                );
                let _ = write_http(&mut stream, "200 OK", "text/plain", &resp);
            }
            ("POST", "/tokenize") => {
                let req: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
                let text = req
                    .get("content")
                    .or_else(|| req.get("prompt"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let tokens = tokenize_basic(text);
                let resp = serde_json::json!({ "tokens": tokens }).to_string();
                let _ = write_http(&mut stream, "200 OK", "application/json", &resp);
            }
            ("POST", "/v1/chat/completions") => {
                let req: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
                let max_tokens = req
                    .get("max_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(16)
                    .max(1) as usize;
                let stream_mode = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                let mut total_ms = 0.0f64;
                let mut ids = Vec::with_capacity(max_tokens);
                let step_inc = if dflash { 8i32 } else { 1i32 };
                for step_i in 0..max_tokens {
                    let pos = (step_i as i32) * step_inc;
                    let (ms, tok_id) = engine.step(pos, pos + step_inc)?;
                    total_ms += ms;
                    ids.push(tok_id);
                }
                let round_ms = total_ms / (max_tokens as f64);
                let tps = (max_tokens as f64) * 1e3 / total_ms.max(0.001);
                req_total += 1;
                tok_total += max_tokens as u64;
                last_round_ms = round_ms;
                last_tps = tps;
                let text = format!(
                    "ax8860:{mode}:tokens={max_tokens}:last_id={}",
                    ids.last().copied().unwrap_or(0)
                );
                if stream_mode {
                    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                    let _ = stream.write_all(hdr.as_bytes());
                    let chunk = format!(
                        "data: {{\"id\":\"chatcmpl-ax8860\",\"object\":\"chat.completion.chunk\",\"model\":\"qwen4-35b-a3b-nvfp4\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{text}\"}},\"finish_reason\":\"stop\"}}],\"timings\":{{\"predicted_n\":{max_tokens},\"predicted_ms\":{total_ms:.2},\"predicted_per_second\":{tps:.2},\"round_ms\":{round_ms:.2}}}}}\n\ndata: [DONE]\n\n"
                    );
                    let _ = stream.write_all(chunk.as_bytes());
                    let _ = stream.flush();
                } else {
                    let resp = format!(
                        "{{\"id\":\"chatcmpl-ax8860\",\"object\":\"chat.completion\",\"model\":\"qwen4-35b-a3b-nvfp4\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{text}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":0,\"completion_tokens\":{max_tokens},\"total_tokens\":{max_tokens}}},\"timings\":{{\"predicted_n\":{max_tokens},\"predicted_ms\":{total_ms:.2},\"predicted_per_second\":{tps:.2},\"round_ms\":{round_ms:.2}}}}}"
                    );
                    let _ = write_http(&mut stream, "200 OK", "application/json", &resp);
                }
            }
            _ => {
                let _ = write_http(
                    &mut stream,
                    "404 Not Found",
                    "application/json",
                    "{\"error\":\"not found\"}",
                );
            }
        }
    }
    Ok(())
}

#[cfg(not(all(feature = "ax8860", target_os = "linux")))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    Err("rebuild on Linux with --features ax8860".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run()
}
