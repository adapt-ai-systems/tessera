//! OpenAI-compatible HTTP/1.1 server with continuous batching for DS4.1-Flash.

use super::tok::{HfBpe, Utf8StreamDecoder, format_ds41_chat};
use super::turbo_host::Ds41TurboCluster;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

enum TokenEvent {
    Delta(String),
    Done {
        prompt_tokens: usize,
        completion_tokens: usize,
        finish_reason: &'static str,
    },
    Error(String),
}

struct PendingReq {
    prompt_ids: Vec<u32>,
    max_tokens: usize,
    stops: Vec<String>,
    stop_ids: Vec<u32>,
    tx: Sender<TokenEvent>,
}

struct ActiveSlot {
    slot_id: usize,
    prompt_ids: Vec<u32>,
    prompt_idx: usize,
    pos: usize,
    next_tok: u32,
    generated: usize,
    max_tokens: usize,
    stops: Vec<String>,
    stop_ids: Vec<u32>,
    text_so_far: String,
    utf8: Utf8StreamDecoder,
    tx: Sender<TokenEvent>,
}

struct SchedulerQueue {
    pending: Mutex<VecDeque<PendingReq>>,
    cv: Condvar,
}

impl SchedulerQueue {
    fn push(&self, req: PendingReq) {
        let mut q = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(req);
        self.cv.notify_one();
    }
}

/// Starts an OpenAI-compatible `/v1/chat/completions` + `/v1/completions` server.
pub fn serve_openai(
    bind_addr: &str,
    cluster: Ds41TurboCluster,
    tok: Arc<HfBpe>,
) -> Result<(), String> {
    let listener = TcpListener::bind(bind_addr).map_err(|e| format!("bind {bind_addr}: {e}"))?;
    let max_batch = cluster.max_batch;
    let queue = Arc::new(SchedulerQueue {
        pending: Mutex::new(VecDeque::new()),
        cv: Condvar::new(),
    });
    let q_eng = Arc::clone(&queue);
    let tok_eng = Arc::clone(&tok);
    std::thread::spawn(move || engine_loop(cluster, tok_eng, q_eng, max_batch));

    eprintln!(
        "ax8860_ds41_turbo_host: OpenAI server listening on http://{bind_addr} (max_batch={max_batch})"
    );
    for incoming in listener.incoming() {
        let Ok(stream) = incoming else { continue };
        let _ = stream.set_nodelay(true);
        let q_c = Arc::clone(&queue);
        let tok_c = Arc::clone(&tok);
        std::thread::spawn(move || handle_http(stream, &tok_c, &q_c));
    }
    Ok(())
}

fn engine_loop(
    mut cluster: Ds41TurboCluster,
    tok: Arc<HfBpe>,
    queue: Arc<SchedulerQueue>,
    max_batch: usize,
) {
    let eos_id = cluster.cfg.eos_token_id;
    let mut free_slots: Vec<usize> = (0..max_batch).rev().collect();
    let mut active: Vec<ActiveSlot> = Vec::with_capacity(max_batch);

    loop {
        {
            let mut q = queue.pending.lock().unwrap_or_else(|e| e.into_inner());
            while active.is_empty() && q.is_empty() {
                q = queue.cv.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            while !free_slots.is_empty()
                && let Some(req) = q.pop_front()
            {
                let sid = free_slots.pop().unwrap();
                if let Err(e) = cluster.reset_slot(sid) {
                    let _ = req.tx.send(TokenEvent::Error(e));
                    free_slots.push(sid);
                    continue;
                }
                if req.prompt_ids.is_empty() {
                    let _ = req.tx.send(TokenEvent::Done {
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        finish_reason: "stop",
                    });
                    free_slots.push(sid);
                    continue;
                }
                active.push(ActiveSlot {
                    slot_id: sid,
                    prompt_ids: req.prompt_ids,
                    prompt_idx: 0,
                    pos: 0,
                    next_tok: 0,
                    generated: 0,
                    max_tokens: req.max_tokens.max(1),
                    stops: req.stops,
                    stop_ids: req.stop_ids,
                    text_so_far: String::new(),
                    utf8: Utf8StreamDecoder::default(),
                    tx: req.tx,
                });
            }
        }

        if cluster.has_mtp()
            && active.len() == 1
            && active[0].prompt_idx >= active[0].prompt_ids.len()
        {
            let mut sl = active.pop().unwrap();
            match cluster.step_spec_decode(sl.slot_id, sl.next_tok, sl.pos) {
                Ok((emitted, n_acc, nxt)) => {
                    sl.pos += n_acc + 1;
                    sl.next_tok = nxt;
                    let mut done = false;
                    for pred in emitted {
                        if emit_slot_token(&mut sl, pred, eos_id, &tok) {
                            done = true;
                            break;
                        }
                    }
                    if done {
                        free_slots.push(sl.slot_id);
                    } else {
                        active.push(sl);
                    }
                }
                Err(e) => {
                    let _ = sl.tx.send(TokenEvent::Error(e));
                    free_slots.push(sl.slot_id);
                }
            }
            continue;
        }

        let mut step_entries = Vec::with_capacity(active.len());
        for sl in &active {
            let tid = if sl.prompt_idx < sl.prompt_ids.len() {
                sl.prompt_ids[sl.prompt_idx]
            } else {
                sl.next_tok
            };
            step_entries.push((sl.slot_id, tid, sl.pos));
        }

        let out_ids = match cluster.step_batch(&step_entries) {
            Ok(ids) => ids,
            Err(e) => {
                for sl in active.drain(..) {
                    let _ = sl.tx.send(TokenEvent::Error(e.clone()));
                    free_slots.push(sl.slot_id);
                }
                continue;
            }
        };

        let mut keep = Vec::with_capacity(active.len());
        for (mut sl, pred) in active.into_iter().zip(out_ids) {
            sl.pos += 1;
            let finished_prompt = if sl.prompt_idx < sl.prompt_ids.len() {
                sl.prompt_idx += 1;
                sl.prompt_idx == sl.prompt_ids.len()
            } else {
                true
            };
            if !finished_prompt {
                keep.push(sl);
                continue;
            }
            sl.next_tok = pred;
            if emit_slot_token(&mut sl, pred, eos_id, &tok) {
                free_slots.push(sl.slot_id);
            } else {
                keep.push(sl);
            }
        }
        active = keep;
    }
}

/// Emits one token and returns `true` when slot finishes.
fn emit_slot_token(sl: &mut ActiveSlot, pred: u32, eos_id: u32, tok: &HfBpe) -> bool {
    if pred == eos_id || pred == tok.eos_id || sl.stop_ids.contains(&pred) {
        let tail = sl.utf8.flush();
        if !tail.is_empty() {
            let _ = sl.tx.send(TokenEvent::Delta(tail));
        }
        let _ = sl.tx.send(TokenEvent::Done {
            prompt_tokens: sl.prompt_ids.len(),
            completion_tokens: sl.generated,
            finish_reason: "stop",
        });
        return true;
    }
    sl.generated += 1;
    let piece = sl.utf8.push(tok.token_bytes(pred));
    let mut hit_stop = false;
    if !piece.is_empty() {
        sl.text_so_far.push_str(&piece);
        for st in &sl.stops {
            if !st.is_empty() && sl.text_so_far.ends_with(st.as_str()) {
                hit_stop = true;
                break;
            }
        }
        if !hit_stop && sl.tx.send(TokenEvent::Delta(piece)).is_err() {
            return true;
        }
    }
    if hit_stop || sl.generated >= sl.max_tokens {
        let _ = sl.tx.send(TokenEvent::Done {
            prompt_tokens: sl.prompt_ids.len(),
            completion_tokens: sl.generated,
            finish_reason: if hit_stop { "stop" } else { "length" },
        });
        return true;
    }
    false
}

fn handle_http(mut stream: TcpStream, tok: &HfBpe, queue: &SchedulerQueue) {
    let Ok(clone) = stream.try_clone() else {
        return;
    };
    let mut rd = BufReader::new(clone);
    let mut req_line = String::new();
    if rd.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let (method, path) = (parts[0], parts[1]);
    let mut content_len = 0usize;
    loop {
        let mut hdr = String::new();
        if rd.read_line(&mut hdr).unwrap_or(0) == 0 {
            break;
        }
        let t = hdr.trim();
        if t.is_empty() {
            break;
        }
        if let Some((k, v)) = t.split_once(':')
            && k.eq_ignore_ascii_case("content-length")
        {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }

    if method == "GET" && path == "/health" {
        write_json(&mut stream, 200, &json!({"status": "ok"}));
        return;
    }
    if method == "GET" && path == "/v1/models" {
        write_json(
            &mut stream,
            200,
            &json!({
                "object": "list",
                "data": [{"id": "DeepSeek-V4.1-Flash", "object": "model"}]
            }),
        );
        return;
    }
    if method != "POST" || (path != "/v1/chat/completions" && path != "/v1/completions") {
        write_json(&mut stream, 404, &json!({"error": "not found"}));
        return;
    }

    let mut body = vec![0u8; content_len];
    if content_len > 0 && rd.read_exact(&mut body).is_err() {
        return;
    }
    let Ok(val) = serde_json::from_slice::<Value>(&body) else {
        write_json(&mut stream, 400, &json!({"error": "invalid json"}));
        return;
    };

    let is_chat = path == "/v1/chat/completions";
    let model = val
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("DeepSeek-V4.1-Flash")
        .to_string();
    let max_tokens = val
        .get("max_tokens")
        .or_else(|| val.get("max_completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(128) as usize;
    let stream_flag = val.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let mut stops = Vec::new();
    if let Some(s) = val.get("stop") {
        if let Some(one) = s.as_str() {
            stops.push(one.to_string());
        } else if let Some(arr) = s.as_array() {
            for item in arr {
                if let Some(st) = item.as_str() {
                    stops.push(st.to_string());
                }
            }
        }
    }

    let prompt_text = if is_chat {
        let mut msgs = Vec::new();
        if let Some(arr) = val.get("messages").and_then(Value::as_array) {
            for m in arr {
                let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
                let content = m.get("content").and_then(Value::as_str).unwrap_or("");
                msgs.push((role.to_string(), content.to_string()));
            }
        }
        format_ds41_chat(&msgs)
    } else {
        val.get("prompt")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    };
    let mut stop_ids = Vec::new();
    for st in &stops {
        if let Some(id) = tok.token_id(st) {
            stop_ids.push(id);
        }
    }
    let prompt_ids = tok.encode(&prompt_text, true);

    let (tx, rx) = mpsc::channel();
    queue.push(PendingReq {
        prompt_ids,
        max_tokens,
        stops,
        stop_ids,
        tx,
    });
    if stream_flag {
        respond_sse(&mut stream, &model, is_chat, rx);
    } else {
        respond_full(&mut stream, &model, is_chat, rx);
    }
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn respond_sse(stream: &mut TcpStream, model: &str, is_chat: bool, rx: Receiver<TokenEvent>) {
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    if stream.write_all(hdr.as_bytes()).is_err() {
        return;
    }
    let id = format!("cmpl-{}", unix_ts());
    let created = unix_ts();
    let obj = if is_chat {
        "chat.completion.chunk"
    } else {
        "text_completion"
    };
    for ev in rx {
        match ev {
            TokenEvent::Delta(text) => {
                let chunk = if is_chat {
                    json!({
                        "id": id, "object": obj, "created": created, "model": model,
                        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}]
                    })
                } else {
                    json!({
                        "id": id, "object": obj, "created": created, "model": model,
                        "choices": [{"index": 0, "text": text, "finish_reason": null}]
                    })
                };
                let line = format!("data: {chunk}\n\n");
                if stream.write_all(line.as_bytes()).is_err() {
                    return;
                }
                let _ = stream.flush();
            }
            TokenEvent::Done {
                prompt_tokens,
                completion_tokens,
                finish_reason,
            } => {
                let chunk = if is_chat {
                    json!({
                        "id": id, "object": obj, "created": created, "model": model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens
                        }
                    })
                } else {
                    json!({
                        "id": id, "object": obj, "created": created, "model": model,
                        "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens
                        }
                    })
                };
                let tail = format!("data: {chunk}\n\ndata: [DONE]\n\n");
                let _ = stream.write_all(tail.as_bytes());
                let _ = stream.flush();
                return;
            }
            TokenEvent::Error(e) => {
                let err = format!("data: {}\n\ndata: [DONE]\n\n", json!({"error": e}));
                let _ = stream.write_all(err.as_bytes());
                return;
            }
        }
    }
}

fn respond_full(stream: &mut TcpStream, model: &str, is_chat: bool, rx: Receiver<TokenEvent>) {
    let mut text = String::new();
    let (mut pt, mut ct, mut reason) = (0usize, 0usize, "stop");
    for ev in rx {
        match ev {
            TokenEvent::Delta(d) => text.push_str(&d),
            TokenEvent::Done {
                prompt_tokens,
                completion_tokens,
                finish_reason,
            } => {
                pt = prompt_tokens;
                ct = completion_tokens;
                reason = finish_reason;
                break;
            }
            TokenEvent::Error(e) => {
                write_json(stream, 500, &json!({"error": e}));
                return;
            }
        }
    }
    let created = unix_ts();
    let body = if is_chat {
        json!({
            "id": format!("chatcmpl-{created}"),
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": reason
            }],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
        })
    } else {
        json!({
            "id": format!("cmpl-{created}"),
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "text": text, "finish_reason": reason}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
        })
    };
    write_json(stream, 200, &body);
}

fn write_json(stream: &mut TcpStream, status: u16, body: &Value) {
    let s = body.to_string();
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Internal Server Error",
    };
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{s}",
        s.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}
