//! DeepSeek-V4.1-Flash model configuration and KV cache pools.

use serde_json::Value;

#[derive(Clone, Debug)]
pub(crate) struct Ds41Config {
    pub vocab_size: usize,
    pub dim: usize,
    pub moe_inter_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_routed_experts: usize,
    pub n_activated_experts: usize,
    pub route_scale: f32,
    pub gate_temp: f32,
    pub norm_topk_prob: bool,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub norm_eps: f32,
    pub window_size: usize,
    pub kv_source_layers: Vec<usize>,
    pub index_source_layers: Vec<usize>,
    pub compress_ratios: Vec<usize>,
    pub original_seq_len: usize,
    pub rope_theta: f32,
    pub compress_rope_theta: f32,
    pub rope_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer: Option<usize>,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<u64>,
    pub engram_max_ngram_size: usize,
    pub engram_vocab_size: u64,
    pub engram_n_heads: usize,
    pub engram_pad_id: u32,
    pub engram_compressed_vocab: usize,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub n_mtp_layers: usize,
    pub dspark_block_size: usize,
    pub dspark_noise_token_id: u32,
    pub dspark_target_layer_ids: Vec<usize>,
    pub dspark_markov_rank: usize,
    pub dspark_n_routed_experts: usize,
    pub dspark_n_activated_experts: usize,
}

impl Ds41Config {
    /// Parses either `dsv41_ref/inference/config.json` or HF `config.json`.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let root: Value = serde_json::from_str(text).map_err(|e| format!("config json: {e}"))?;
        let v = root.get("text_config").unwrap_or(&root);
        let u = |keys: &[&str], def: usize| -> usize {
            for k in keys {
                if let Some(n) = v.get(*k).and_then(Value::as_u64) {
                    return n as usize;
                }
            }
            def
        };
        let f = |keys: &[&str], def: f32| -> f32 {
            for k in keys {
                if let Some(n) = v.get(*k).and_then(Value::as_f64) {
                    return n as f32;
                }
            }
            def
        };
        let uvec = |keys: &[&str]| -> Vec<usize> {
            for k in keys {
                if let Some(arr) = v.get(*k).and_then(Value::as_array) {
                    return arr
                        .iter()
                        .filter_map(Value::as_u64)
                        .map(|n| n as usize)
                        .collect();
                }
            }
            Vec::new()
        };
        let u64vec = |keys: &[&str]| -> Vec<u64> {
            for k in keys {
                if let Some(arr) = v.get(*k).and_then(Value::as_array) {
                    return arr.iter().filter_map(Value::as_u64).collect();
                }
            }
            Vec::new()
        };
        let n_layers = u(&["n_layers", "num_hidden_layers"], 40);
        let mut compress_ratios = uvec(&["compress_ratios"]);
        if compress_ratios.len() < n_layers {
            compress_ratios = (0..n_layers)
                .map(|l| {
                    if l < 2 {
                        0
                    } else if l < 20 {
                        2
                    } else {
                        1
                    }
                })
                .collect();
        }
        compress_ratios.truncate(n_layers);
        let rs = v.get("rope_scaling");
        let rope_factor = rs
            .and_then(|r| r.get("factor").and_then(Value::as_f64))
            .map(|x| x as f32)
            .unwrap_or_else(|| f(&["rope_factor"], 16.0));
        let original_seq_len = rs
            .and_then(|r| {
                r.get("original_max_position_embeddings")
                    .and_then(Value::as_u64)
            })
            .map(|x| x as usize)
            .unwrap_or_else(|| u(&["original_seq_len"], 65_536));
        let beta_fast = rs
            .and_then(|r| r.get("beta_fast").and_then(Value::as_f64))
            .map(|x| x as f32)
            .unwrap_or_else(|| f(&["beta_fast"], 32.0));
        let beta_slow = rs
            .and_then(|r| r.get("beta_slow").and_then(Value::as_f64))
            .map(|x| x as f32)
            .unwrap_or_else(|| f(&["beta_slow"], 1.0));
        let cand_src = v
            .get("candidate_source_layer")
            .or_else(|| v.get("candidate_source_layer_id"))
            .and_then(Value::as_i64)
            .and_then(|x| (x >= 0).then_some(x as usize));
        let bos = root
            .get("bos_token_id")
            .or_else(|| v.get("bos_token_id"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let eos = root
            .get("eos_token_id")
            .or_else(|| v.get("eos_token_id"))
            .and_then(|x| {
                x.as_u64()
                    .or_else(|| x.as_array().and_then(|a| a.first()?.as_u64()))
            })
            .unwrap_or(1) as u32;
        Ok(Self {
            vocab_size: u(&["vocab_size"], 129_280),
            dim: u(&["dim", "hidden_size"], 5120),
            moe_inter_dim: u(&["moe_inter_dim", "moe_intermediate_size"], 2304),
            n_layers,
            n_heads: u(&["n_heads", "num_attention_heads"], 64),
            n_routed_experts: u(&["n_routed_experts"], 384),
            n_activated_experts: u(&["n_activated_experts", "num_experts_per_tok"], 6),
            route_scale: f(&["route_scale", "routed_scaling_factor"], 1.5),
            gate_temp: f(&["gate_temp"], 1.0),
            norm_topk_prob: v
                .get("norm_topk_prob")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            head_dim: u(&["head_dim"], 512),
            rope_head_dim: u(&["rope_head_dim", "qk_rope_head_dim"], 64),
            norm_eps: f(&["norm_eps", "rms_norm_eps"], 1e-20),
            window_size: u(&["window_size", "sliding_window"], 128),
            kv_source_layers: uvec(&["kv_source_layers", "kv_source_layer_ids"]),
            index_source_layers: uvec(&["index_source_layers", "index_source_layer_ids"]),
            compress_ratios,
            original_seq_len,
            rope_theta: f(&["rope_theta"], 10_000.0),
            compress_rope_theta: f(&["compress_rope_theta"], 160_000.0),
            rope_factor,
            beta_fast,
            beta_slow,
            index_n_heads: u(&["index_n_heads"], 32),
            index_head_dim: u(&["index_head_dim"], 128),
            index_topk: u(&["index_topk"], 512),
            candidate_source_layer: cand_src,
            candidate_topk_blocks: u(&["candidate_topk_blocks"], 2048),
            candidate_block_size: u(&["candidate_block_size"], 8),
            hc_mult: u(&["hc_mult"], 4),
            hc_sinkhorn_iters: u(&["hc_sinkhorn_iters"], 20),
            hc_eps: f(&["hc_eps"], 1e-6),
            engram_layer_ids: uvec(&["engram_layer_ids"]),
            engram_num_embeddings: u64vec(&["engram_num_embeddings"]),
            engram_max_ngram_size: u(&["engram_max_ngram_size"], 4),
            engram_vocab_size: u(&["engram_vocab_size"], 16_000_000) as u64,
            engram_n_heads: u(&["engram_n_heads"], 8),
            engram_pad_id: u(&["engram_pad_id", "engram_pad_token_id"], 2) as u32,
            engram_compressed_vocab: u(&["engram_compressed_vocab_size"], 99_092),
            bos_token_id: bos,
            eos_token_id: eos,
            n_mtp_layers: u(&["n_mtp_layers", "num_nextn_predict_layers"], 3),
            dspark_block_size: u(&["dspark_block_size"], 5),
            dspark_noise_token_id: u(&["dspark_noise_token_id"], 128_799) as u32,
            dspark_target_layer_ids: {
                let ids = uvec(&["dspark_target_layer_ids"]);
                if ids.is_empty() {
                    vec![
                        n_layers.saturating_sub(3),
                        n_layers.saturating_sub(2),
                        n_layers.saturating_sub(1),
                    ]
                } else {
                    ids
                }
            },
            dspark_markov_rank: u(&["dspark_markov_rank"], 256),
            dspark_n_routed_experts: u(&["dspark_n_routed_experts"], 128),
            dspark_n_activated_experts: u(
                &["dspark_n_activated_experts", "dspark_num_experts_per_tok"],
                3,
            ),
        })
    }

    pub fn is_kv_source(&self, l: usize) -> bool {
        self.kv_source_layers.contains(&l)
    }

    pub fn is_index_source(&self, l: usize) -> bool {
        self.index_source_layers.contains(&l)
    }

    pub fn engram_slot(&self, l: usize) -> Option<usize> {
        self.engram_layer_ids.iter().position(|&id| id == l)
    }
}

pub(crate) type KvPoolSnap = Vec<(usize, Vec<f32>, Vec<f32>)>;

pub(crate) struct KvCaches {
    pub(crate) win_kv: Vec<Vec<u16>>,
    pub(crate) comp_kv: Vec<Vec<u16>>,
    pub(crate) idx_k: Vec<Vec<f32>>,
    pub(crate) pool_kv: Vec<Vec<f32>>,
    pub(crate) pool_sc: Vec<Vec<f32>>,
    pub(crate) shared_comp_l: usize,
    pub(crate) shared_idx_l: usize,
    pub(crate) shared_topk: Vec<usize>,
    pub(crate) shared_cands: Vec<bool>,
}

impl KvCaches {
    pub(crate) fn new(cfg: &Ds41Config, max_seq: usize) -> Self {
        let mut win_kv = Vec::with_capacity(cfg.n_layers);
        let mut comp_kv = Vec::with_capacity(cfg.n_layers);
        let mut idx_k = Vec::with_capacity(cfg.n_layers);
        let mut pool_kv = Vec::with_capacity(cfg.n_layers);
        let mut pool_sc = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            win_kv.push(vec![0u16; cfg.window_size * cfg.head_dim]);
            let r = cfg.compress_ratios[l];
            if cfg.is_kv_source(l) && r > 0 {
                let cap = max_seq.div_ceil(r);
                comp_kv.push(vec![0u16; cap * cfg.head_dim]);
                idx_k.push(vec![0.0f32; cap * cfg.index_head_dim]);
                if r > 1 {
                    pool_kv.push(vec![0.0f32; r * cfg.head_dim]);
                    pool_sc.push(vec![f32::NEG_INFINITY; r * cfg.head_dim]);
                } else {
                    pool_kv.push(Vec::new());
                    pool_sc.push(Vec::new());
                }
            } else {
                comp_kv.push(Vec::new());
                idx_k.push(Vec::new());
                pool_kv.push(Vec::new());
                pool_sc.push(Vec::new());
            }
        }
        Self {
            win_kv,
            comp_kv,
            idx_k,
            pool_kv,
            pool_sc,
            shared_comp_l: 0,
            shared_idx_l: 0,
            shared_topk: Vec::new(),
            shared_cands: Vec::new(),
        }
    }

    pub(crate) fn reset(&mut self) {
        for v in &mut self.win_kv {
            v.fill(0);
        }
        for v in &mut self.comp_kv {
            v.fill(0);
        }
        for v in &mut self.idx_k {
            v.fill(0.0);
        }
        for v in &mut self.pool_kv {
            v.fill(0.0);
        }
        for v in &mut self.pool_sc {
            v.fill(f32::NEG_INFINITY);
        }
        self.shared_topk.clear();
        self.shared_cands.clear();
    }

    /// Snapshots per-layer ratio-2 pooling buffers for lossless MTP verify rollback.
    #[cfg(feature = "ax8860")]
    pub(crate) fn snapshot_pools(&self) -> KvPoolSnap {
        let mut out = Vec::new();
        for (l, (pkv, psc)) in self.pool_kv.iter().zip(&self.pool_sc).enumerate() {
            if !pkv.is_empty() {
                out.push((l, pkv.clone(), psc.clone()));
            }
        }
        out
    }

    /// Restores ratio-2 pooling buffers from verify snapshot.
    #[cfg(feature = "ax8860")]
    pub(crate) fn restore_pools(&mut self, snap: &KvPoolSnap) {
        for (l, pkv, psc) in snap {
            self.pool_kv[*l].copy_from_slice(pkv);
            self.pool_sc[*l].copy_from_slice(psc);
        }
    }

    #[cfg(feature = "ax8860")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pool_comp_latent(
        &mut self,
        l: usize,
        pos: usize,
        ratio: usize,
        hd: usize,
        eps: f32,
        ckv: &[f32],
        g_raw: &[u16],
        cn: &[f32],
    ) -> Option<Vec<f32>> {
        use super::ops::rms_norm_f32;
        use tessera_ax8860::qwen4::gguf::bf16_to_f32;

        let pslot = pos % ratio;
        let pkv = &mut self.pool_kv[l];
        let psc = &mut self.pool_sc[l];
        for d in 0..hd {
            pkv[pslot * hd + d] = ckv[d];
            psc[pslot * hd + d] = bf16_to_f32(g_raw[d]);
        }
        self.shared_comp_l = l;
        if !(pos + 1).is_multiple_of(ratio) {
            return None;
        }
        let mut pooled = vec![0.0f32; hd];
        if ratio == 2 {
            for (d, slot) in pooled.iter_mut().enumerate() {
                let w0 = tessera_ax8860::qwen4::math::sigmoid(psc[d] - psc[hd + d]);
                *slot = pkv[d] * w0 + pkv[hd + d] * (1.0 - w0);
            }
        } else {
            for (d, slot) in pooled.iter_mut().enumerate() {
                let mut mx = f32::NEG_INFINITY;
                for s in 0..ratio {
                    mx = mx.max(psc[s * hd + d]);
                }
                let mut ex = [0.0f32; 4];
                let mut sm = 0.0f32;
                for s in 0..ratio {
                    ex[s] = tessera_ax8860::qwen4::math::fast_exp(psc[s * hd + d] - mx);
                    sm += ex[s];
                }
                let mut acc = 0.0f32;
                for s in 0..ratio {
                    acc += pkv[s * hd + d] * (ex[s] / sm);
                }
                *slot = acc;
            }
        }
        let mut lat = vec![0.0f32; hd];
        rms_norm_f32(&pooled, cn, eps, &mut lat);
        Some(lat)
    }

    #[cfg(feature = "ax8860")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_idx_k(
        &mut self,
        pool: Option<&tessera_ax8860::qwen4::pool::ThreadPool>,
        l: usize,
        pos: usize,
        ratio: usize,
        hd: usize,
        id: usize,
        rd: usize,
        eps: f32,
        lat: &[f32],
        wk: &[f32],
        kn: &[f32],
        yarn: &super::ops::RopeTable,
    ) {
        use super::ops::{apply_rope_interleaved, quant_fp4_act, rms_norm_f32};
        use tessera_ax8860::qwen4::math::dot_f32;

        let mut k_raw = vec![0.0f32; id];
        if let Some(p) = pool {
            let k_ptr = k_raw.as_mut_ptr() as usize;
            p.parallel_n(8, |tid, nt| {
                let lo = id * tid / nt;
                let hi = id * (tid + 1) / nt;
                for r in lo..hi {
                    let v = dot_f32(lat, &wk[r * hd..(r + 1) * hd]);
                    unsafe { *(k_ptr as *mut f32).add(r) = v };
                }
            });
        } else {
            for r in 0..id {
                k_raw[r] = dot_f32(lat, &wk[r * hd..(r + 1) * hd]);
            }
        }
        let mut k_n = vec![0.0f32; id];
        rms_norm_f32(&k_raw, kn, eps, &mut k_n);
        let (lcos, lsin) = yarn.slice(pos + 1 - ratio);
        apply_rope_interleaved(&mut k_n[id - rd..id], lcos, lsin, false);
        quant_fp4_act(&mut k_n, 32, false);
        let cslot = pos / ratio;
        self.idx_k[l][cslot * id..(cslot + 1) * id].copy_from_slice(&k_n);
        self.shared_idx_l = l;
    }

    #[cfg(feature = "ax8860")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_sparse_topk(
        &mut self,
        pool: Option<&tessera_ax8860::qwen4::pool::ThreadPool>,
        cfg: &Ds41Config,
        l: usize,
        pos: usize,
        ratio: usize,
        iq_row: &[u16],
        x_norm: &[f32],
        wp: &[f32],
        yarn: &super::ops::RopeTable,
    ) {
        use super::ops::{apply_rope_interleaved, quant_fp4_act, select_cand_blocks};
        use tessera_ax8860::qwen4::math::{bf16_to_f32_slice, dot_f32};

        let comp_len = (pos + 1) / ratio;
        if comp_len == 0 {
            self.shared_topk.clear();
            return;
        }
        let (id, ih, rd, dim) = (
            cfg.index_head_dim,
            cfg.index_n_heads,
            cfg.rope_head_dim,
            cfg.dim,
        );
        let (rcos, rsin) = yarn.slice(pos);
        let mut iq = vec![0.0f32; ih * id];
        bf16_to_f32_slice(iq_row, &mut iq);
        for hh in 0..ih {
            apply_rope_interleaved(
                &mut iq[hh * id + (id - rd)..(hh + 1) * id],
                rcos,
                rsin,
                false,
            );
        }
        quant_fp4_act(&mut iq, 32, false);
        let w_scale = ((id * ih) as f32).sqrt().recip();
        let mut wts = vec![0.0f32; ih];
        if let Some(p) = pool {
            let w_ptr = wts.as_mut_ptr() as usize;
            p.parallel_n(8, |tid, nt| {
                let lo = ih * tid / nt;
                let hi = ih * (tid + 1) / nt;
                for hh in lo..hi {
                    let v = dot_f32(x_norm, &wp[hh * dim..(hh + 1) * dim]) * w_scale;
                    unsafe { *(w_ptr as *mut f32).add(hh) = v };
                }
            });
        } else {
            for hh in 0..ih {
                wts[hh] = dot_f32(x_norm, &wp[hh * dim..(hh + 1) * dim]) * w_scale;
            }
        }
        let ik = &self.idx_k[self.shared_idx_l];
        let mut scores = vec![0.0f32; comp_len];
        if let Some(p) = pool
            && comp_len >= 16
        {
            let s_ptr = scores.as_mut_ptr() as usize;
            p.parallel_n(8, |tid, nt| {
                let lo = comp_len * tid / nt;
                let hi = comp_len * (tid + 1) / nt;
                for t in lo..hi {
                    let kt = &ik[t * id..(t + 1) * id];
                    let mut acc = 0.0f32;
                    for (hh, &w) in wts.iter().enumerate() {
                        let d = dot_f32(&iq[hh * id..(hh + 1) * id], kt);
                        if d > 0.0 {
                            acc += d * w;
                        }
                    }
                    unsafe { *(s_ptr as *mut f32).add(t) = acc };
                }
            });
        } else {
            for (t, sc) in scores.iter_mut().enumerate() {
                let kt = &ik[t * id..(t + 1) * id];
                let mut acc = 0.0f32;
                for (hh, &w) in wts.iter().enumerate() {
                    let d = dot_f32(&iq[hh * id..(hh + 1) * id], kt);
                    if d > 0.0 {
                        acc += d * w;
                    }
                }
                *sc = acc;
            }
        }
        if cfg.candidate_source_layer == Some(l) {
            self.shared_cands = select_cand_blocks(
                &scores,
                comp_len,
                cfg.candidate_topk_blocks,
                cfg.candidate_block_size,
            );
        } else if cfg.candidate_source_layer.is_some_and(|s| s < l) {
            for (t, slot) in scores.iter_mut().enumerate() {
                if !self.shared_cands.get(t).copied().unwrap_or(false) {
                    *slot = f32::NEG_INFINITY;
                }
            }
        }
        let topk = cfg.index_topk.min(comp_len);
        let mut order: Vec<usize> = (0..comp_len).collect();
        order.select_nth_unstable_by(topk - 1, |&a, &b_i| scores[b_i].total_cmp(&scores[a]));
        order.truncate(topk);
        order.sort_unstable();
        self.shared_topk = order;
    }
}

#[cfg(feature = "ax8860")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn quant_win_kv(
    pool: &tessera_ax8860::qwen4::pool::ThreadPool,
    kv_raw: &[u16],
    kv_cmm: &mut [super::fast_cpu::KvCmmSlot],
    reqs: &[super::turbo_proto::SlotStepReq],
    l: usize,
    n_layers: usize,
    window_size: usize,
    hd: usize,
) -> Result<(), String> {
    use super::fast_cpu::{ATTN_WIN_PAD, KvCmmSlot, quant_fp8_row};
    let n = reqs.len();
    let total_el = n_layers * ATTN_WIN_PAD * hd;
    if n > 1 {
        let raw_ptr = kv_raw.as_ptr() as usize;
        let kc_ptr = kv_cmm.as_mut_ptr() as usize;
        pool.parallel_n(n.min(8), |tid, nt| {
            for b in (tid..n).step_by(nt) {
                let sid = reqs[b].slot_id as usize;
                let wslot = (reqs[b].pos as usize) % window_size;
                let row_off = (l * ATTN_WIN_PAD + wslot) * hd;
                unsafe {
                    let src = std::slice::from_raw_parts((raw_ptr as *const u16).add(b * hd), hd);
                    let kc = &mut *(kc_ptr as *mut KvCmmSlot).add(sid);
                    let dst = &mut kc.win_kv.as_u16_mut(total_el)[row_off..row_off + hd];
                    quant_fp8_row(src, dst);
                    let _ = kc.win_kv.flush_slice_fast(row_off * 2, hd * 2);
                }
            }
        });
    } else {
        let sid = reqs[0].slot_id as usize;
        let wslot = (reqs[0].pos as usize) % window_size;
        let row_off = (l * ATTN_WIN_PAD + wslot) * hd;
        let dst = &mut kv_cmm[sid].win_kv.as_u16_mut(total_el)[row_off..row_off + hd];
        quant_fp8_row(&kv_raw[..hd], dst);
        kv_cmm[sid].win_kv.flush_slice_fast(row_off * 2, hd * 2)?;
    }
    Ok(())
}
