//! Pure-Rust HuggingFace `tokenizer.json` ByteLevel BPE encoder/decoder for GLM-5.3.

use serde_json::Value;
use std::collections::HashMap;

fn byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    let mut extra = 256u32;
    for b in 0..=255u8 {
        let keep = matches!(b, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff);
        let cp = if keep {
            u32::from(b)
        } else {
            let v = extra;
            extra += 1;
            v
        };
        let ch = char::from_u32(cp).unwrap();
        b2u[b as usize] = ch;
        u2b.insert(ch, b);
    }
    (b2u, u2b)
}

#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_punct(c: char) -> bool {
    !c.is_whitespace() && !is_letter(c) && !c.is_numeric()
}

fn contraction_len(b: &[u8]) -> usize {
    if b.len() < 2 || b[0] != b'\'' {
        return 0;
    }
    let a = b[1].to_ascii_lowercase();
    if b.len() >= 3 {
        let c = b[2].to_ascii_lowercase();
        if matches!((a, c), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return 3;
        }
    }
    if matches!(a, b's' | b't' | b'm' | b'd') {
        return 2;
    }
    0
}

/// GPT-4 / GLM-5.3 ByteLevel pre-tokenizer split.
fn pretokenize<'a>(s: &'a str, out: &mut Vec<&'a str>) {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let rest = &s[i..];
        let cl = contraction_len(&bytes[i..]);
        if cl > 0 {
            out.push(&s[i..i + cl]);
            i += cl;
            continue;
        }
        let mut it = rest.char_indices();
        let (_, c0) = it.next().unwrap();
        let c0_len = c0.len_utf8();
        if is_letter(c0) {
            let mut end = c0_len;
            for (idx, ch) in it {
                if !is_letter(ch) {
                    break;
                }
                end = idx + ch.len_utf8();
            }
            out.push(&rest[..end]);
            i += end;
            continue;
        }
        if c0 != '\r'
            && c0 != '\n'
            && !c0.is_numeric()
            && let Some((_, c1)) = it.clone().next()
            && is_letter(c1)
        {
            let mut end = c0_len;
            for (idx, ch) in it {
                if !is_letter(ch) {
                    break;
                }
                end = idx + ch.len_utf8();
            }
            out.push(&rest[..end]);
            i += end;
            continue;
        }
        if c0.is_numeric() {
            let mut end = c0_len;
            let mut count = 1usize;
            for (idx, ch) in it {
                if count < 3 && ch.is_numeric() {
                    end = idx + ch.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            out.push(&rest[..end]);
            i += end;
            continue;
        }
        let sp_punct = c0 == ' ' && it.clone().next().is_some_and(|(_, c1)| is_punct(c1));
        if is_punct(c0) || sp_punct {
            let mut end = c0_len;
            let mut saw_nl = false;
            for (idx, ch) in it {
                if !saw_nl && is_punct(ch) {
                    end = idx + ch.len_utf8();
                } else if ch == '\r' || ch == '\n' {
                    saw_nl = true;
                    end = idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&rest[..end]);
            i += end;
            continue;
        }
        if c0.is_whitespace() {
            let mut ws_end = c0_len;
            let mut nl_end = if c0 == '\r' || c0 == '\n' { c0_len } else { 0 };
            let mut last_ws_start = 0usize;
            for (idx, ch) in it {
                if ch == '\r' || ch == '\n' {
                    ws_end = idx + ch.len_utf8();
                    nl_end = ws_end;
                } else if ch.is_whitespace() {
                    if nl_end > 0 {
                        break;
                    }
                    last_ws_start = idx;
                    ws_end = idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            let take = if nl_end > 0 {
                nl_end
            } else if ws_end < rest.len() && last_ws_start > 0 {
                last_ws_start
            } else {
                ws_end
            };
            out.push(&rest[..take]);
            i += take;
            continue;
        }
        out.push(&rest[..c0_len]);
        i += c0_len;
    }
}

/// Pure-Rust GLM-5.3 BPE tokenizer parsed from HuggingFace `tokenizer.json`.
pub struct Glm53Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_piece: Vec<String>,
    id_is_special: Vec<bool>,
    merges: HashMap<(String, String), usize>,
    specials: Vec<(String, u32)>,
    b2u: [char; 256],
    u2b: HashMap<char, u8>,
}

impl Glm53Tokenizer {
    pub fn from_json(text: &str) -> Result<Self, String> {
        let root: Value =
            serde_json::from_str(text).map_err(|e| format!("parse tokenizer.json: {e}"))?;
        let vocab_obj = root["model"]["vocab"]
            .as_object()
            .ok_or("missing model.vocab in tokenizer.json")?;
        let mut max_id = 0usize;
        for v in vocab_obj.values() {
            if let Some(id) = v.as_u64() {
                max_id = max_id.max(id as usize);
            }
        }
        if let Some(added) = root["added_tokens"].as_array() {
            for item in added {
                if let Some(id) = item["id"].as_u64() {
                    max_id = max_id.max(id as usize);
                }
            }
        }
        let mut vocab = HashMap::with_capacity(vocab_obj.len() + 64);
        let mut id_to_piece = vec![String::new(); max_id + 1];
        let mut id_is_special = vec![false; max_id + 1];
        for (tok, id_v) in vocab_obj {
            if let Some(id) = id_v.as_u64() {
                let idx = id as usize;
                vocab.insert(tok.clone(), id as u32);
                id_to_piece[idx] = tok.clone();
            }
        }
        let mut specials = Vec::new();
        if let Some(added) = root["added_tokens"].as_array() {
            for item in added {
                if let (Some(id), Some(content)) = (item["id"].as_u64(), item["content"].as_str()) {
                    let idx = id as usize;
                    vocab.insert(content.to_string(), id as u32);
                    id_to_piece[idx] = content.to_string();
                    id_is_special[idx] = true;
                    specials.push((content.to_string(), id as u32));
                }
            }
        }
        specials.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut merges = HashMap::new();
        if let Some(arr) = root["model"]["merges"].as_array() {
            merges.reserve(arr.len());
            for (rank, entry) in arr.iter().enumerate() {
                match entry {
                    Value::Array(pair) if pair.len() == 2 => {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merges.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                    Value::String(s) => {
                        if let Some((a, b)) = s.split_once(' ') {
                            merges.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                    _ => {}
                }
            }
        }
        let (b2u, u2b) = byte_tables();
        Ok(Self {
            vocab,
            id_to_piece,
            id_is_special,
            merges,
            specials,
            b2u,
            u2b,
        })
    }

    pub fn token_id(&self, tok: &str) -> Option<u32> {
        self.vocab.get(tok).copied()
    }

    fn bpe_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mut word: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.b2u[b as usize].to_string())
            .collect();
        if word.is_empty() {
            return;
        }
        while word.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..word.len() - 1 {
                if let Some(&r) = self.merges.get(&(word[i].clone(), word[i + 1].clone()))
                    && r < best_rank
                {
                    best_rank = r;
                    best_idx = i;
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let merged = format!("{}{}", word[best_idx], word[best_idx + 1]);
            word[best_idx] = merged;
            word.remove(best_idx + 1);
        }
        for sym in word {
            if let Some(&id) = self.vocab.get(&sym) {
                out.push(id);
            }
        }
    }

    /// Encodes `text` (honoring exact special tokens like `[gMASK]`, `<sop>`, `<|user|>`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        let mut pieces = Vec::new();
        while pos < text.len() {
            let mut matched = None;
            for (sp, id) in &self.specials {
                if !sp.is_empty() && text[pos..].starts_with(sp.as_str()) {
                    matched = Some((sp.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched {
                out.push(id);
                pos += len;
                continue;
            }
            let mut next_sp = text.len();
            for (sp, _) in &self.specials {
                if !sp.is_empty()
                    && let Some(rel) = text[pos..].find(sp.as_str())
                {
                    next_sp = next_sp.min(pos + rel);
                }
            }
            pieces.clear();
            pretokenize(&text[pos..next_sp], &mut pieces);
            for p in &pieces {
                self.bpe_piece(p, &mut out);
            }
            pos = next_sp;
        }
        out
    }

    /// Encodes a GLM-5.3 chat conversation using `[gMASK]<sop><|user|>\n...<|assistant|>\n`.
    pub fn encode_chat(&self, messages: &[(String, String)]) -> Vec<u32> {
        let mut prompt = String::new();
        if self.token_id("[gMASK]").is_some() && self.token_id("<sop>").is_some() {
            prompt.push_str("[gMASK]<sop>");
        }
        for (role, content) in messages {
            match role.as_str() {
                "system" => {
                    prompt.push_str("<|system|>\n");
                    prompt.push_str(content);
                }
                "assistant" => {
                    prompt.push_str("<|assistant|>\n");
                    prompt.push_str(content);
                }
                _ => {
                    prompt.push_str("<|user|>\n");
                    prompt.push_str(content);
                }
            }
        }
        prompt.push_str("<|assistant|>\n");
        self.encode(&prompt)
    }

    /// Decodes token IDs back into UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let idx = id as usize;
            if idx >= self.id_to_piece.len() {
                continue;
            }
            if self.id_is_special[idx] {
                if !skip_special {
                    bytes.extend_from_slice(self.id_to_piece[idx].as_bytes());
                }
                continue;
            }
            for ch in self.id_to_piece[idx].chars() {
                if let Some(&b) = self.u2b.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut tmp = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
