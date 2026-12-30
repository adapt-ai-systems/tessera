//! Pure-Rust HuggingFace `tokenizer.json` byte-level BPE encoder and decoder.

use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

use tessera_ax8860::qwen4::bpe::byte_tables as gpt2_byte_tables;

/// Pure-Rust byte-level BPE tokenizer loaded from HuggingFace `tokenizer.json`.
pub struct HfBpe {
    vocab: HashMap<String, u32>,
    id_to_bytes: Vec<Vec<u8>>,
    merges: HashMap<(String, String), usize>,
    specials: Vec<(String, u32)>,
    b2c: [char; 256],
    pub bos_id: u32,
    pub eos_id: u32,
}

impl HfBpe {
    /// Loads a `tokenizer.json` file from disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let txt =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_json(&txt)
    }

    /// Parses HuggingFace `tokenizer.json` JSON text.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let root: Value = serde_json::from_str(text).map_err(|e| format!("tokenizer json: {e}"))?;
        let (b2c, c2b) = gpt2_byte_tables();
        let mut vocab = HashMap::new();
        let mut max_id = 0usize;
        if let Some(obj) = root.pointer("/model/vocab").and_then(Value::as_object) {
            for (k, v) in obj {
                if let Some(id) = v.as_u64() {
                    let u = id as u32;
                    vocab.insert(k.clone(), u);
                    max_id = max_id.max(u as usize);
                }
            }
        }
        let mut specials = Vec::new();
        if let Some(arr) = root.get("added_tokens").and_then(Value::as_array) {
            for item in arr {
                let Some(content) = item.get("content").and_then(Value::as_str) else {
                    continue;
                };
                let Some(id) = item.get("id").and_then(Value::as_u64) else {
                    continue;
                };
                let u = id as u32;
                vocab.insert(content.to_string(), u);
                max_id = max_id.max(u as usize);
                specials.push((content.to_string(), u));
            }
        }
        specials.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut id_to_bytes = vec![Vec::new(); max_id + 1];
        let spec_set: HashMap<&str, u32> =
            specials.iter().map(|(s, id)| (s.as_str(), *id)).collect();
        for (tok, &id) in &vocab {
            let bytes = if spec_set.contains_key(tok.as_str()) {
                tok.as_bytes().to_vec()
            } else {
                let mut out = Vec::with_capacity(tok.len());
                let mut all_mapped = true;
                for ch in tok.chars() {
                    if let Some(&b) = c2b.get(&ch) {
                        out.push(b);
                    } else {
                        all_mapped = false;
                        break;
                    }
                }
                if all_mapped {
                    out
                } else {
                    tok.as_bytes().to_vec()
                }
            };
            id_to_bytes[id as usize] = bytes;
        }

        let mut merges = HashMap::new();
        if let Some(arr) = root.pointer("/model/merges").and_then(Value::as_array) {
            for (rank, entry) in arr.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                } else if let Some(pair) = entry.as_array()
                    && pair.len() == 2
                    && let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str())
                {
                    merges.insert((a.to_string(), b.to_string()), rank);
                }
            }
        }

        let bos_id = vocab.get("<｜begin▁of▁sentence｜>").copied().unwrap_or(0);
        let eos_id = vocab
            .get("<｜end▁of▁sentence｜>")
            .or_else(|| vocab.get("<|im_end|>"))
            .copied()
            .unwrap_or(1);

        Ok(Self {
            vocab,
            id_to_bytes,
            merges,
            specials,
            b2c,
            bos_id,
            eos_id,
        })
    }

    /// Encodes `text` into token IDs, matching special tokens verbatim first.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if add_bos {
            ids.push(self.bos_id);
        }
        let mut pos = 0usize;
        let mut plain_start = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            let mut matched = None;
            for (sp, id) in &self.specials {
                if rest.starts_with(sp.as_str()) {
                    matched = Some((sp.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched {
                if pos > plain_start {
                    self.encode_plain(&text[plain_start..pos], &mut ids);
                }
                ids.push(id);
                pos += len;
                plain_start = pos;
            } else {
                let ch = rest.chars().next().expect("non-empty rest");
                pos += ch.len_utf8();
            }
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], &mut ids);
        }
        ids
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let mut pieces = Vec::new();
        split_pieces(text, &mut pieces);
        for piece in pieces {
            self.encode_piece(piece, out);
        }
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        let mut syms: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.b2c[b as usize].to_string())
            .collect();
        while syms.len() > 1 {
            let mut best = None;
            for i in 0..syms.len() - 1 {
                if let Some(&rank) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone()))
                    && best.is_none_or(|(br, _)| rank < br)
                {
                    best = Some((rank, i));
                }
            }
            let Some((_, idx)) = best else { break };
            let merged = format!("{}{}", syms[idx], syms[idx + 1]);
            syms[idx] = merged;
            syms.remove(idx + 1);
        }
        for s in syms {
            if let Some(&id) = self.vocab.get(&s) {
                out.push(id);
            }
        }
    }

    /// Looks up exact token ID for a literal string.
    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.vocab.get(s).copied()
    }

    /// Returns raw decoded bytes for token `id`.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.id_to_bytes
            .get(id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Decodes a full token sequence into a UTF-8 string.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Streaming UTF-8 decoder that buffers trailing incomplete codepoints.
#[derive(Default)]
pub(crate) struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    /// Appends raw token bytes and returns all complete UTF-8 text.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        out.push_str(std::str::from_utf8(&self.pending[..valid]).unwrap());
                        self.pending.drain(..valid);
                    }
                    if let Some(bad_len) = e.error_len() {
                        self.pending.drain(..bad_len);
                    } else {
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        // Drop trailing incomplete UTF-8 bytes without emitting `\u{fffd}`.
        self.pending.clear();
        String::new()
    }
}

/// Formats OpenAI chat messages using DeepSeek-V4.1 prompt markers.
pub(crate) fn format_ds41_chat(messages: &[(String, String)]) -> String {
    let mut out = String::new();
    for (role, content) in messages {
        match role.as_str() {
            "system" => {
                out.push_str(content);
                out.push('\n');
            }
            "user" => {
                out.push_str("<｜User｜>");
                out.push_str(content);
            }
            "assistant" => {
                out.push_str("<｜Assistant｜>");
                out.push_str(content);
                out.push_str("<｜end▁of▁sentence｜>");
            }
            _ => {
                out.push_str(content);
            }
        }
    }
    out.push_str("<｜Assistant｜>");
    out
}

fn split_pieces<'a>(s: &'a str, out: &mut Vec<&'a str>) {
    let mut i = 0usize;
    while i < s.len() {
        let rest = &s[i..];
        let mut chars = rest.char_indices();
        let (_, c0) = chars.next().expect("non-empty");
        if c0.is_alphabetic() {
            let mut end = c0.len_utf8();
            for (o, c) in chars {
                if c.is_alphabetic() {
                    end = o + c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&s[i..i + end]);
            i += end;
        } else if c0 == ' ' {
            if let Some((o1, c1)) = chars.next()
                && c1.is_alphabetic()
            {
                let mut end = o1 + c1.len_utf8();
                for (o, c) in chars {
                    if c.is_alphabetic() {
                        end = o + c.len_utf8();
                    } else {
                        break;
                    }
                }
                out.push(&s[i..i + end]);
                i += end;
            } else {
                out.push(&s[i..i + 1]);
                i += 1;
            }
        } else if c0.is_numeric() {
            let end = c0.len_utf8();
            out.push(&s[i..i + end]);
            i += end;
        } else if c0 == '\n' || c0 == '\r' {
            let mut end = c0.len_utf8();
            for (o, c) in chars {
                if c == '\n' || c == '\r' {
                    end = o + c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&s[i..i + end]);
            i += end;
        } else {
            let end = c0.len_utf8();
            out.push(&s[i..i + end]);
            i += end;
        }
    }
}
