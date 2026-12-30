//! Minimal OpenAI-compatible HTTP server for resident GLM-5.3 serving.

use super::tokenizer::Glm53Tokenizer;
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Generation result and timing metrics.
pub struct GenResult {
    pub prompt_tokens: usize,
    pub out_ids: Vec<u32>,
    pub text: String,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub tok_per_s: f64,
}

fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, Vec<u8>), String> {
    let mut raw = Vec::with_capacity(4096);
    let mut buf = [0u8; 4096];
    let header_end = loop {
        let n = stream
            .read(&mut buf)
            .map_err(|e| format!("http read: {e}"))?;
        if n == 0 {
            return Err("eof before headers".into());
        }
        raw.extend_from_slice(&buf[..n]);
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
        if raw.len() > 65536 {
            return Err("headers too large".into());
        }
    };
    let head_str = String::from_utf8_lossy(&raw[..header_end]);
    let mut lines = head_str.lines();
    let req_line = lines.next().ok_or("empty request")?;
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
    let mut body = raw[header_end..].to_vec();
    while body.len() < content_len {
        let n = stream
            .read(&mut buf)
            .map_err(|e| format!("http body: {e}"))?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&buf[..n]);
    }
    body.truncate(content_len);
    Ok((method, path, body))
}

fn write_http_json(stream: &mut TcpStream, status: &str, body: &Value) {
    let payload = body.to_string();
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

/// Serves OpenAI endpoints until `/shutdown` or `stop_flag` becomes true.
#[allow(clippy::too_many_arguments)]
pub fn serve_openai_http<F>(
    addr: &str,
    model_name: &str,
    comm_mode: &str,
    n_layers: usize,
    tokenizer: Option<&Glm53Tokenizer>,
    stop_flag: &AtomicBool,
    mut generate: F,
) -> Result<(), String>
where
    F: FnMut(&[u32], usize) -> Result<GenResult, String>,
{
    let listener = TcpListener::bind(addr).map_err(|e| format!("bind {addr}: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking: {e}"))?;
    eprintln!(
        "ax8860_glm53_host: serving OpenAI HTTP on http://{addr} (layers={n_layers}, comm={comm_mode})"
    );
    while !stop_flag.load(Ordering::SeqCst) {
        let mut stream = match listener.accept() {
            Ok((s, _)) => s,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(25));
                continue;
            }
            Err(e) => return Err(format!("accept: {e}")),
        };
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
        let (method, path, body) = match read_http_request(&mut stream) {
            Ok(v) => v,
            Err(_) => continue,
        };
        match (method.as_str(), path.as_str()) {
            ("GET", "/health") => write_http_json(
                &mut stream,
                "200 OK",
                &json!({"status": "ok", "model": model_name, "layers": n_layers, "comm": comm_mode}),
            ),
            ("GET", "/v1/models") => write_http_json(
                &mut stream,
                "200 OK",
                &json!({"object": "list", "data": [{"id": model_name, "object": "model"}]}),
            ),
            ("POST", "/shutdown") => {
                write_http_json(&mut stream, "200 OK", &json!({"status": "shutting_down"}));
                break;
            }
            ("POST", "/v1/completions") => {
                let req: Value = match serde_json::from_slice(&body) {
                    Ok(v) => v,
                    Err(e) => {
                        write_http_json(
                            &mut stream,
                            "400 Bad Request",
                            &json!({"error": e.to_string()}),
                        );
                        continue;
                    }
                };
                let max_tok = req["max_tokens"].as_u64().unwrap_or(32) as usize;
                let ids: Result<Vec<u32>, String> = if let Some(arr) = req["token_ids"].as_array() {
                    Ok(arr
                        .iter()
                        .filter_map(Value::as_u64)
                        .map(|x| x as u32)
                        .collect())
                } else if let Some(p) = req["prompt"].as_str() {
                    match tokenizer {
                        Some(tok) => Ok(tok.encode(p)),
                        None => Err("tokenizer.json not loaded".into()),
                    }
                } else {
                    Err("missing prompt or token_ids".into())
                };
                match ids.and_then(|v| generate(&v, max_tok)) {
                    Ok(g) => write_http_json(
                        &mut stream,
                        "200 OK",
                        &json!({
                            "object": "text_completion",
                            "model": model_name,
                            "choices": [{"index": 0, "text": g.text, "finish_reason": "stop"}],
                            "token_ids": g.out_ids,
                            "usage": {
                                "prompt_tokens": g.prompt_tokens,
                                "completion_tokens": g.out_ids.len(),
                                "total_tokens": g.prompt_tokens + g.out_ids.len()
                            },
                            "timings": {
                                "prefill_ms": g.prefill_ms,
                                "decode_ms": g.decode_ms,
                                "tok_per_s": g.tok_per_s
                            }
                        }),
                    ),
                    Err(e) => write_http_json(
                        &mut stream,
                        "500 Internal Server Error",
                        &json!({"error": e}),
                    ),
                }
            }
            ("POST", "/v1/chat/completions") => {
                let req: Value = match serde_json::from_slice(&body) {
                    Ok(v) => v,
                    Err(e) => {
                        write_http_json(
                            &mut stream,
                            "400 Bad Request",
                            &json!({"error": e.to_string()}),
                        );
                        continue;
                    }
                };
                let max_tok = req["max_tokens"].as_u64().unwrap_or(64) as usize;
                let Some(tok) = tokenizer else {
                    write_http_json(
                        &mut stream,
                        "500 Internal Server Error",
                        &json!({"error": "tokenizer.json not loaded"}),
                    );
                    continue;
                };
                let mut msgs = Vec::new();
                if let Some(arr) = req["messages"].as_array() {
                    for m in arr {
                        let role = m["role"].as_str().unwrap_or("user").to_string();
                        let content = m["content"].as_str().unwrap_or("").to_string();
                        msgs.push((role, content));
                    }
                }
                let ids = tok.encode_chat(&msgs);
                match generate(&ids, max_tok) {
                    Ok(g) => write_http_json(
                        &mut stream,
                        "200 OK",
                        &json!({
                            "object": "chat.completion",
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "message": {"role": "assistant", "content": g.text},
                                "finish_reason": "stop"
                            }],
                            "token_ids": g.out_ids,
                            "usage": {
                                "prompt_tokens": g.prompt_tokens,
                                "completion_tokens": g.out_ids.len(),
                                "total_tokens": g.prompt_tokens + g.out_ids.len()
                            },
                            "timings": {
                                "prefill_ms": g.prefill_ms,
                                "decode_ms": g.decode_ms,
                                "tok_per_s": g.tok_per_s
                            }
                        }),
                    ),
                    Err(e) => write_http_json(
                        &mut stream,
                        "500 Internal Server Error",
                        &json!({"error": e}),
                    ),
                }
            }
            _ => write_http_json(&mut stream, "404 Not Found", &json!({"error": "not found"})),
        }
    }
    Ok(())
}
