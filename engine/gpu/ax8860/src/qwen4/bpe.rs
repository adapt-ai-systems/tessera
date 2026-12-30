//! GPT-2 byte-level BPE tokenizer from GGUF metadata.

use super::gguf::{GgufFile, GgufVal};
use std::collections::HashMap;

pub fn byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).expect("gpt2 unicode scalar");
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

#[inline]
fn is_mark(c: char) -> bool {
    let u = c as u32;
    (0x0300..=0x036F).contains(&u)
        || (0x1AB0..=0x1AFF).contains(&u)
        || (0x1DC0..=0x1DFF).contains(&u)
        || (0x20D0..=0x20FF).contains(&u)
        || (0xFE20..=0xFE2F).contains(&u)
}

#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic() || is_mark(c)
}

#[inline]
fn is_punct(c: char) -> bool {
    !c.is_whitespace() && !is_letter(c) && !c.is_numeric()
}

fn contraction_len(b: &[u8]) -> usize {
    if b.first() != Some(&b'\'') {
        return 0;
    }
    if b.len() >= 3 {
        let p = [b[1].to_ascii_lowercase(), b[2].to_ascii_lowercase()];
        if p == *b"re" || p == *b"ve" || p == *b"ll" {
            return 3;
        }
    }
    if b.len() >= 2 && matches!(b[1].to_ascii_lowercase(), b's' | b't' | b'm' | b'd') {
        return 2;
    }
    0
}

fn scan_letters(mut end: usize, chars: std::str::CharIndices<'_>) -> usize {
    for (off, ch) in chars {
        if is_letter(ch) {
            end = off + ch.len_utf8();
        } else {
            break;
        }
    }
    end
}

fn pretokenize<'a>(s: &'a str, out: &mut Vec<&'a str>) {
    let mut i = 0usize;
    while i < s.len() {
        let rest = &s[i..];
        let clen = contraction_len(rest.as_bytes());
        if clen > 0 {
            out.push(&s[i..i + clen]);
            i += clen;
            continue;
        }
        let mut chars = rest.char_indices();
        let (_, c0) = chars.next().expect("non-empty rest");
        if is_letter(c0) {
            let end = scan_letters(c0.len_utf8(), chars);
            out.push(&s[i..i + end]);
            i += end;
            continue;
        }
        if c0 != '\r'
            && c0 != '\n'
            && !c0.is_numeric()
            && let Some((off1, c1)) = chars.next()
            && is_letter(c1)
        {
            let end = scan_letters(off1 + c1.len_utf8(), chars);
            out.push(&s[i..i + end]);
            i += end;
            continue;
        }
        if c0.is_numeric() {
            let end = c0.len_utf8();
            out.push(&s[i..i + end]);
            i += end;
            continue;
        }
        let mut it = rest.char_indices();
        let (_, first) = it.next().expect("non-empty rest");
        let punct_start = if first == ' ' {
            it.next()
                .filter(|&(_, c1)| is_punct(c1))
                .map(|(o, c)| o + c.len_utf8())
        } else if is_punct(first) {
            Some(first.len_utf8())
        } else {
            None
        };
        if let Some(mut end) = punct_start {
            for (off, ch) in it {
                if is_punct(ch) {
                    end = off + ch.len_utf8();
                } else {
                    break;
                }
            }
            for (off, ch) in rest[end..].char_indices() {
                if ch == '\r' || ch == '\n' {
                    end += off + ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&s[i..i + end]);
            i += end;
            continue;
        }
        if c0.is_whitespace() {
            let mut nl_end = 0usize;
            for (off, ch) in rest.char_indices() {
                if ch == '\r' || ch == '\n' {
                    nl_end = off + ch.len_utf8();
                } else if !ch.is_whitespace() {
                    break;
                }
            }
            if nl_end > 0 {
                out.push(&s[i..i + nl_end]);
                i += nl_end;
                continue;
            }
            let (mut ws_end, mut prev_end, mut has_non_ws) = (0usize, 0usize, false);
            for (off, ch) in rest.char_indices() {
                if ch.is_whitespace() {
                    prev_end = ws_end;
                    ws_end = off + ch.len_utf8();
                } else {
                    has_non_ws = true;
                    break;
                }
            }
            let end = if has_non_ws && prev_end > 0 {
                prev_end
            } else {
                ws_end
            };
            out.push(&s[i..i + end]);
            i += end;
            continue;
        }
        let end = c0.len_utf8();
        out.push(&s[i..i + end]);
        i += end;
    }
}

pub struct Tokenizer {
    byte_ids: [u32; 256],
    merges: HashMap<(u32, u32), (usize, u32)>,
    added: Vec<(String, u32)>,
    id_bytes: Vec<Vec<u8>>,
    pub eos_id: u32,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let tokens = match gguf.kv.get("tokenizer.ggml.tokens") {
            Some(GgufVal::StrArr(v)) => v,
            _ => return Err("GGUF missing tokenizer.ggml.tokens".into()),
        };
        let merges_arr = match gguf.kv.get("tokenizer.ggml.merges") {
            Some(GgufVal::StrArr(v)) => v,
            _ => return Err("GGUF missing tokenizer.ggml.merges".into()),
        };
        let ttypes = match gguf.kv.get("tokenizer.ggml.token_type") {
            Some(GgufVal::I32Arr(v)) => Some(v.as_slice()),
            _ => None,
        };
        let eos_id = gguf.kv_u64("tokenizer.ggml.eos_token_id", 248_046) as u32;
        let (b2c, c2b) = byte_tables();
        let mut vocab = HashMap::with_capacity(tokens.len());
        let mut id_bytes = Vec::with_capacity(tokens.len());
        let mut added = Vec::new();

        for (idx, tok) in tokens.iter().enumerate() {
            let id = idx as u32;
            vocab.insert(tok.as_str(), id);
            let tt = ttypes.and_then(|s| s.get(idx).copied()).unwrap_or(1);
            if tt == 3 || tt == 4 {
                if !tok.is_empty() {
                    added.push((tok.clone(), id));
                }
                id_bytes.push(tok.as_bytes().to_vec());
            } else {
                let mut raw = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    if let Some(&b) = c2b.get(&ch) {
                        raw.push(b);
                    } else {
                        let mut tmp = [0u8; 4];
                        raw.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                }
                id_bytes.push(raw);
            }
        }
        added.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut byte_ids = [0u32; 256];
        let mut tmp = [0u8; 4];
        for b in 0..256 {
            let s = b2c[b].encode_utf8(&mut tmp);
            byte_ids[b] = *vocab
                .get(s)
                .ok_or_else(|| format!("missing byte vocab entry {b}"))?;
        }
        let mut merges = HashMap::with_capacity(merges_arr.len());
        let mut joined = String::with_capacity(64);
        for (rank, entry) in merges_arr.iter().enumerate() {
            let Some((a, b)) = entry.split_once(' ') else {
                continue;
            };
            if let (Some(&ia), Some(&ib)) = (vocab.get(a), vocab.get(b)) {
                joined.clear();
                joined.push_str(a);
                joined.push_str(b);
                if let Some(&iab) = vocab.get(joined.as_str()) {
                    merges.insert((ia, ib), (rank, iab));
                }
            }
        }
        Ok(Self {
            byte_ids,
            merges,
            added,
            id_bytes,
            eos_id,
        })
    }

    fn bpe_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mut ids: Vec<u32> = piece.bytes().map(|b| self.byte_ids[b as usize]).collect();
        while ids.len() > 1 {
            let (mut best_r, mut best_p, mut best_m) = (usize::MAX, usize::MAX, 0u32);
            for i in 0..ids.len() - 1 {
                if let Some(&(rank, merged)) = self.merges.get(&(ids[i], ids[i + 1]))
                    && rank < best_r
                {
                    (best_r, best_p, best_m) = (rank, i, merged);
                }
            }
            if best_p == usize::MAX {
                break;
            }
            let pair = (ids[best_p], ids[best_p + 1]);
            let (mut w, mut r) = (0usize, 0usize);
            while r < ids.len() {
                if r + 1 < ids.len() && ids[r] == pair.0 && ids[r + 1] == pair.1 {
                    ids[w] = best_m;
                    w += 1;
                    r += 2;
                } else {
                    ids[w] = ids[r];
                    w += 1;
                    r += 1;
                }
            }
            ids.truncate(w);
        }
        out.extend_from_slice(&ids);
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        let mut pieces = Vec::new();
        while !rest.is_empty() {
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (tok, id) in &self.added {
                if let Some(pos) = rest.find(tok.as_str()) {
                    let take = earliest
                        .is_none_or(|(ep, el, _)| pos < ep || (pos == ep && tok.len() > el));
                    if take {
                        earliest = Some((pos, tok.len(), *id));
                    }
                }
            }
            match earliest {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        pieces.clear();
                        pretokenize(&rest[..pos], &mut pieces);
                        for p in &pieces {
                            self.bpe_piece(p, &mut out);
                        }
                    }
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    pieces.clear();
                    pretokenize(rest, &mut pieces);
                    for p in &pieces {
                        self.bpe_piece(p, &mut out);
                    }
                    break;
                }
            }
        }
        out
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut buf = Vec::new();
        for &id in ids {
            if let Some(b) = self.id_bytes.get(id as usize) {
                buf.extend_from_slice(b);
            }
        }
        buf
    }

    pub fn decode_token(&self, id: u32) -> String {
        let b = self
            .id_bytes
            .get(id as usize)
            .map_or(&[][..], Vec::as_slice);
        String::from_utf8_lossy(b).into_owned()
    }
}
