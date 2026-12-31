//! Host-side 4-chip MaixBlade HDMA slab loader + UserWorker cluster driver.

use super::doorbell::{
    DS41_B1_BATCH, DS41_B2_BATCH, DS41_B4_BATCH, DS41_B8_BATCH, DS41_B16_BATCH, DS41_ENGRAM_CHUNK,
    DS41_ENGRAM_CHUNKS, DS41_ENGRAM_IN, DS41_HIDDEN, DS41_IDX_OUT, DS41_INNER_RAW, DS41_KV_DIM,
    DS41_O_GRP_IN, DS41_O_TP4_IN, DS41_Q_RANK_PAD, DS41_Q_RANK_RAW, DS41_Q_TP4, DS41_VOCAB_CHUNK,
    DS41_VOCAB_CHUNKS, DS41_VOCAB_TP4_RAW,
};
use super::mtp::{
    DsparkHeads, SPLIT_SLICE_BYTES, dspark_verify_greedy, load_mtp_for_rank,
    pack_layer_experts_parallel, tp4_total_slices,
};
use super::ops::{NgramHasher, build_token_map};
use super::turbo_proto::{
    COMM_C2C, CpuLayer, MSG_C2C_HELLO, MSG_ERROR, MSG_MTP_VERIFY_REQ, MSG_READY, MSG_SHUTDOWN,
    MSG_STEP_BATCH_RESP, MSG_WEIGHTS_DONE, OP_ALLREDUCE_BF16, OP_BARRIER, PhyLayer, PhyManifest,
    PhyProj, Reader, SlotStepReq, TurboConfigMsg, decode_c2c_hello, decode_error,
    decode_step_resp_log, encode_c2c_table, encode_config, encode_cpu_final, encode_cpu_layer,
    encode_manifest, encode_mtp_commit, encode_mtp_cpu_layer, encode_mtp_cpu_meta,
    encode_mtp_draft_req, encode_mtp_manifest, encode_mtp_markov_req, encode_reset_slot,
    encode_step_req, reduce_bf16_bytes,
};
use super::weights::Ds41Config;
use crate::axcl_rt::{AxclDevBuf, AxclDeviceCtx, AxclRuntime};
use crate::nvfp4_st::StDir;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tessera_ax8860::qwen4::gguf::f32_to_bf16;

/// Configuration for the 4-chip MaixBlade host HDMA + on-chip worker cluster.
pub struct TurboHostCfg {
    pub model_dir: PathBuf,
    pub worker_bin: String,
    pub lib_path: Option<String>,
    pub devices: Option<Vec<i32>>,
    pub max_batch: usize,
    pub max_seq: usize,
    pub max_layers: Option<usize>,
    pub bos_guard: bool,
    pub comm_mode: u8,
    pub c2c_channels: u8,
    pub require_1hop: bool,
    pub debug_layer0: bool,
    pub profile: bool,
    pub mtp: bool,
    pub mtp_steps: usize,
    pub worker_threads: usize,
    pub cache_dir: String,
}

/// Packs one layer into a contiguous staging slab.
type ProjOffs = (usize, usize, usize);

pub(crate) struct SlabPacker {
    buf: Vec<u8>,
}

impl SlabPacker {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    fn alloc(&mut self, len: usize) -> usize {
        let off = self.buf.len().next_multiple_of(64);
        self.buf.resize(off + len, 0);
        off
    }

    #[allow(clippy::too_many_arguments)]
    fn add_proj_gs(
        &mut self,
        st: &StDir,
        stem: &str,
        r0: usize,
        r1: usize,
        c0: usize,
        c1: usize,
        pad_rows: usize,
        pad_k: usize,
    ) -> Result<(ProjOffs, f32), String> {
        let w_bytes = pad_rows * (pad_k / 2);
        let s_bytes = pad_rows * (pad_k.next_multiple_of(512) / 16);
        let f_bytes = pad_rows * 2;
        let w_off = self.alloc(w_bytes);
        let s_off = self.alloc(s_bytes);
        let f_off = self.alloc(f_bytes);
        let mut w_tmp = vec![0u8; w_bytes];
        let mut s_tmp = vec![0u8; s_bytes];
        let gs = st.load_nvfp4(
            stem, r0, r1, c0, c1, pad_rows, pad_k, &mut w_tmp, &mut s_tmp,
        )?;
        self.buf[w_off..w_off + w_bytes].copy_from_slice(&w_tmp);
        self.buf[s_off..s_off + s_bytes].copy_from_slice(&s_tmp);
        let fb = f32_to_bf16(gs).to_le_bytes();
        for r in 0..pad_rows {
            self.buf[f_off + 2 * r] = fb[0];
            self.buf[f_off + 2 * r + 1] = fb[1];
        }
        Ok(((w_off, s_off, f_off), gs))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_mxfp8(
        &mut self,
        st: &StDir,
        stem: &str,
        r0: usize,
        r1: usize,
        c0: usize,
        c1: usize,
        pad_rows: usize,
        pad_k: usize,
    ) -> Result<(usize, usize), String> {
        let w_bytes = pad_rows * pad_k;
        let s_bytes = pad_rows * (pad_k / 16);
        let w_off = self.alloc(w_bytes);
        let s_off = self.alloc(s_bytes);
        let mut w_tmp = vec![0u8; w_bytes];
        let mut s_tmp = vec![0u8; s_bytes];
        st.load_mxfp8(
            stem, r0, r1, c0, c1, pad_rows, pad_k, &mut w_tmp, &mut s_tmp,
        )?;
        self.buf[w_off..w_off + w_bytes].copy_from_slice(&w_tmp);
        self.buf[s_off..s_off + s_bytes].copy_from_slice(&s_tmp);
        Ok((w_off, s_off))
    }

    pub(crate) fn add_hc_bf16(&mut self, st: &StDir, key: &str) -> Result<(usize, usize), String> {
        let mat = st.read_f32(key, 0, 0)?;
        let w_off = self.alloc(mat.len() * 2);
        for (i, &v) in mat.iter().enumerate() {
            let b = f32_to_bf16(v).to_le_bytes();
            self.buf[w_off + 2 * i] = b[0];
            self.buf[w_off + 2 * i + 1] = b[1];
        }
        Ok((w_off, 0))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_proj(
        &mut self,
        st: &StDir,
        stem: &str,
        r0: usize,
        r1: usize,
        c0: usize,
        c1: usize,
        pad_rows: usize,
        pad_k: usize,
    ) -> Result<(usize, usize, usize), String> {
        Ok(self
            .add_proj_gs(st, stem, r0, r1, c0, c1, pad_rows, pad_k)?
            .0)
    }

    pub(crate) fn upload(self, ctx: &AxclDeviceCtx) -> Result<AxclDevBuf, String> {
        let dev = ctx.alloc_with_pa(self.buf.len(), false)?;
        ctx.h2d(&dev, &self.buf)?;
        Ok(dev)
    }
}

pub(crate) fn rel_proj(base: u64, offs: (usize, usize, usize)) -> PhyProj {
    PhyProj {
        w: base + offs.0 as u64,
        s: base + offs.1 as u64,
        f: base + offs.2 as u64,
    }
}

pub(crate) fn rel_mxfp8(base: u64, offs: (usize, usize)) -> PhyProj {
    PhyProj {
        w: base + offs.0 as u64,
        s: base + offs.1 as u64,
        f: 0,
    }
}

struct RankHandle {
    slabs: Vec<AxclDevBuf>,
    pid: u32,
    ctx: AxclDeviceCtx,
}

/// Active 4-chip MaixBlade DS4.1-Flash cluster driven from AMD x86_64 host.
pub struct Ds41TurboCluster {
    st: Arc<StDir>,
    pub(crate) cfg: Ds41Config,
    pub max_batch: usize,
    pub load_s: f64,
    embed: Vec<u16>,
    hashers: Vec<Option<NgramHasher>>,
    dspark_heads: Option<DsparkHeads>,
    mtp_steps: usize,
    ranks: Vec<RankHandle>,
    _rt: Arc<AxclRuntime>,
}

impl Ds41TurboCluster {
    pub fn eos_token_id(&self) -> u32 {
        self.cfg.eos_token_id
    }

    pub fn n_layers(&self) -> usize {
        self.cfg.n_layers
    }

    pub fn has_mtp(&self) -> bool {
        self.dspark_heads.is_some()
    }

    /// Streams weights via 4-chip HDMA and starts workers.
    pub fn start(hcfg: &TurboHostCfg) -> Result<Self, String> {
        let t0 = Instant::now();
        let st = Arc::new(StDir::open(&hcfg.model_dir)?);
        let cfg_txt = fs::read_to_string(hcfg.model_dir.join("config.json"))
            .map_err(|e| format!("read config.json: {e}"))?;
        let tok_txt = fs::read_to_string(hcfg.model_dir.join("tokenizer.json")).ok();
        let mut cfg = Ds41Config::from_json(&cfg_txt)?;
        if let Some(lim) = hcfg.max_layers {
            cfg.n_layers = cfg.n_layers.min(lim);
        }
        let has_mtp = st.has("mtp.0.main_proj.weight") && st.has("mtp.2.markov_head.embed.weight");
        let use_mtp = hcfg.mtp && has_mtp && cfg.n_layers >= 40;
        let max_batch = hcfg.max_batch.clamp(1, DS41_B16_BATCH);
        let mtp_steps = if hcfg.mtp_steps == 0 {
            cfg.dspark_block_size
        } else {
            hcfg.mtp_steps.clamp(1, cfg.dspark_block_size)
        };

        let rt = Arc::new(AxclRuntime::open(hcfg.lib_path.as_deref())?);
        let dev_ids = match &hcfg.devices {
            Some(ids) => ids.clone(),
            None => rt.discover_ranks(4)?,
        };
        if dev_ids.len() != 4 {
            return Err(format!("expected 4 AX8860P devices, got {dev_ids:?}"));
        }
        eprintln!(
            "ax8860_ds41_turbo_host: devices={dev_ids:?} layers={} max_batch={max_batch} comm={} ch={} mtp_present={has_mtp} mtp_active={use_mtp}",
            cfg.n_layers,
            if hcfg.comm_mode == COMM_C2C {
                "c2c"
            } else {
                "host-inproc"
            },
            hcfg.c2c_channels
        );

        let embed = st.read_bf16("embed.weight", 0, cfg.vocab_size)?;
        let final_norm = Arc::new(st.read_f32("norm.weight", 0, 0)?);
        let dspark_heads = if use_mtp {
            Some(DsparkHeads::load(
                &st,
                cfg.vocab_size,
                cfg.dspark_markov_rank,
            )?)
        } else {
            None
        };

        let cfg_msg = Arc::new(encode_config(&TurboConfigMsg {
            config_json: cfg_txt,
            max_layers: cfg.n_layers as u32,
            max_batch: max_batch as u32,
            max_seq: hcfg.max_seq as u32,
            bos_guard: hcfg.bos_guard,
            comm_mode: hcfg.comm_mode,
            c2c_channels: hcfg.c2c_channels,
            require_1hop: hcfg.require_1hop,
            debug_layer0: hcfg.debug_layer0,
            profile: hcfg.profile,
            mtp: use_mtp,
        }));

        let mut threads = Vec::with_capacity(4);
        for (rank, &dev_id) in dev_ids.iter().enumerate() {
            let rt_c = Arc::clone(&rt);
            let st_c = Arc::clone(&st);
            let cfg_c = cfg.clone();
            let fn_c = Arc::clone(&final_norm);
            let cmsg_c = Arc::clone(&cfg_msg);
            let wbin = hcfg.worker_bin.clone();
            let cdir = hcfg.cache_dir.clone();
            let wthr = hcfg.worker_threads;
            threads.push(std::thread::spawn(move || {
                load_and_spawn_rank(
                    rt_c, st_c, cfg_c, fn_c, cmsg_c, rank, dev_id, &wbin, &cdir, wthr, use_mtp,
                )
            }));
        }

        let mut ranks = Vec::with_capacity(4);
        for (r, h) in threads.into_iter().enumerate() {
            ranks.push(
                h.join()
                    .map_err(|_| format!("rank {r} loader panicked"))??,
            );
        }

        if hcfg.comm_mode == COMM_C2C {
            let mut infos = Vec::with_capacity(4);
            for (r, rh) in ranks.iter().enumerate() {
                rh.ctx.make_current()?;
                let frame = rh.ctx.worker_recv_framed(rh.pid)?;
                let mut rd = Reader::new(&frame);
                let op = rd.u8()?;
                if op == MSG_ERROR {
                    let msg = decode_error(&mut rd).unwrap_or_else(|e| e);
                    return Err(format!("rank {r} worker init error: {msg}"));
                }
                if op != MSG_C2C_HELLO {
                    return Err(format!("rank {r} expected MSG_C2C_HELLO, got {op:#x}"));
                }
                let (_ridx, ep) = decode_c2c_hello(&mut rd)?;
                infos.push(ep);
            }
            infos.sort_by_key(|e| e.rank);
            let tbl = encode_c2c_table(0, &infos);
            for rh in &ranks {
                rh.ctx.make_current()?;
                rh.ctx.worker_send_framed(rh.pid, &tbl)?;
            }
        }

        for (r, rh) in ranks.iter().enumerate() {
            rh.ctx.make_current()?;
            let frame = rh.ctx.worker_recv_framed(rh.pid)?;
            if frame.first().copied() == Some(MSG_ERROR) {
                let mut rd = Reader::new(&frame[1..]);
                let msg = decode_error(&mut rd).unwrap_or_else(|e| e);
                return Err(format!("rank {r} worker error before READY: {msg}"));
            }
            if frame.first().copied() != Some(MSG_READY) {
                return Err(format!("rank {r} failed to send MSG_READY"));
            }
        }

        let mut hashers = Vec::with_capacity(max_batch);
        if !cfg.engram_layer_ids.is_empty() {
            let tmap = tok_txt
                .as_deref()
                .map(|j| build_token_map(j, cfg.vocab_size))
                .transpose()?;
            for _ in 0..max_batch {
                hashers.push(Some(NgramHasher::build(&cfg, tmap.clone())?));
            }
        } else {
            for _ in 0..max_batch {
                hashers.push(None);
            }
        }

        let load_s = t0.elapsed().as_secs_f64();
        eprintln!("ax8860_ds41_turbo_host: 4-chip HDMA + worker boot ready in {load_s:.2}s");
        Ok(Self {
            _rt: rt,
            st,
            cfg,
            max_batch,
            load_s,
            embed,
            hashers,
            dspark_heads,
            mtp_steps,
            ranks,
        })
    }

    /// Resets KV cache and Engram state for one slot.
    pub fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        if let Some(Some(h)) = self.hashers.get_mut(slot) {
            h.reset();
        }
        let msg = encode_reset_slot(slot as u32);
        for rh in &self.ranks {
            rh.ctx.make_current()?;
            rh.ctx.worker_send_framed(rh.pid, &msg)?;
        }
        Ok(())
    }

    /// Runs one batched decode/prefill step for `entries: &[(slot_id, token_id, pos)]`.
    pub fn step_batch(&mut self, entries: &[(usize, u32, usize)]) -> Result<Vec<u32>, String> {
        self.run_step_op(entries, false)
    }

    /// Runs a causal batched prefill chunk for one slot.
    pub fn step_causal_chunk(
        &mut self,
        entries: &[(usize, u32, usize)],
    ) -> Result<Vec<u32>, String> {
        self.run_step_op(entries, true)
    }

    fn run_step_op(
        &mut self,
        entries: &[(usize, u32, usize)],
        is_mtp_verify: bool,
    ) -> Result<Vec<u32>, String> {
        let n = entries.len();
        if n == 0 || (!is_mtp_verify && n > self.max_batch) {
            return Err(format!(
                "step_batch n={n} exceeds max_batch={}",
                self.max_batch
            ));
        }
        let t_step = Instant::now();
        let dim = self.cfg.dim;
        let mut eng_jobs: Vec<(usize, usize, Vec<u64>)> = Vec::new();
        let mut reqs = Vec::with_capacity(n);
        for (row_idx, &(slot, tid, pos)) in entries.iter().enumerate() {
            let off = (tid as usize) * dim;
            if off + dim > self.embed.len() {
                return Err(format!("token_id {tid} out of embed range"));
            }
            if let Some(Some(h)) = self.hashers.get_mut(slot) {
                let eids = h.push_token(tid);
                for (eslot, &elayer) in self.cfg.engram_layer_ids.iter().enumerate() {
                    if elayer < self.cfg.n_layers {
                        eng_jobs.push((row_idx, elayer, eids[eslot].clone()));
                    }
                }
            }
            reqs.push(SlotStepReq {
                slot_id: slot as u32,
                pos: pos as u32,
                is_bos: tid == self.cfg.bos_token_id,
                embed: self.embed[off..off + dim].to_vec(),
                engrams: Vec::new(),
            });
        }
        if !eng_jobs.is_empty() {
            let st_ref = &self.st;
            let results: Vec<(usize, Result<Vec<u16>, String>)> = std::thread::scope(|sc| {
                let mut hs = Vec::with_capacity(eng_jobs.len());
                for (row_idx, elayer, ids) in &eng_jobs {
                    hs.push(sc.spawn(move || (*row_idx, st_ref.read_engram(*elayer, ids))));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (row_idx, res) in results {
                reqs[row_idx].engrams.push(res?);
            }
        }
        let eng_ms = t_step.elapsed().as_secs_f64() * 1e3;
        let t_ipc = Instant::now();
        let mut req_bytes = encode_step_req(&reqs);
        if is_mtp_verify {
            req_bytes[0] = MSG_MTP_VERIFY_REQ;
        }
        for rh in &self.ranks {
            rh.ctx.make_current()?;
            rh.ctx.worker_send_framed(rh.pid, &req_bytes)?;
        }
        self.pump_until_picks(n, entries[0].2, t_step, t_ipc, eng_ms)
    }

    fn pump_until_ready(&self) -> Result<(), String> {
        let _ = self.pump_workers(0, 0, Instant::now(), Instant::now(), 0.0, true)?;
        Ok(())
    }

    fn pump_until_picks(
        &self,
        n: usize,
        pos0: usize,
        t_step: Instant,
        t_ipc: Instant,
        eng_ms: f64,
    ) -> Result<Vec<u32>, String> {
        self.pump_workers(n, pos0, t_step, t_ipc, eng_ms, false)
    }

    fn pump_workers(
        &self,
        n: usize,
        pos0: usize,
        t_step: Instant,
        t_ipc: Instant,
        eng_ms: f64,
        want_ready: bool,
    ) -> Result<Vec<u32>, String> {
        let mut frames: Vec<Vec<u8>> = Vec::with_capacity(4);
        loop {
            frames.clear();
            for rh in &self.ranks {
                rh.ctx.make_current()?;
                frames.push(rh.ctx.worker_recv_framed(rh.pid)?);
            }
            for (r, f) in frames.iter().enumerate() {
                if f.first().copied() == Some(MSG_ERROR) {
                    let mut rd = Reader::new(&f[1..]);
                    let msg = decode_error(&mut rd).unwrap_or_else(|e| e);
                    return Err(format!("rank {r} worker step error: {msg}"));
                }
            }
            let op = *frames[0].first().ok_or("empty worker message")?;
            match op {
                OP_ALLREDUCE_BF16 => {
                    let n_el = u32::from_le_bytes(frames[0][1..5].try_into().unwrap()) as usize;
                    let bytes = n_el * 2;
                    let slices: Vec<&[u8]> = (0..4).map(|r| &frames[r][5..5 + bytes]).collect();
                    let mut out = vec![0u8; bytes];
                    reduce_bf16_bytes(&slices, &mut out);
                    for rh in &self.ranks {
                        rh.ctx.make_current()?;
                        rh.ctx.worker_send_framed(rh.pid, &out)?;
                    }
                }
                OP_BARRIER => {
                    for rh in &self.ranks {
                        rh.ctx.make_current()?;
                        rh.ctx.worker_send_framed(rh.pid, &[1u8])?;
                    }
                }
                MSG_READY if want_ready => return Ok(Vec::new()),
                MSG_STEP_BATCH_RESP if !want_ready => {
                    let mut best_id = vec![u32::MAX; n];
                    let mut best_val = vec![f32::NEG_INFINITY; n];
                    for f in &frames {
                        let mut rd = Reader::new(&f[1..]);
                        let (picks, log) = decode_step_resp_log(&mut rd)?;
                        if !log.is_empty() {
                            for line in log.lines() {
                                eprintln!("{line}");
                            }
                            if pos0 == 20 {
                                eprintln!(
                                    "[host-prof pos=20 n={n}] host_total={:.2}ms (engram={eng_ms:.2}ms ipc+worker={:.2}ms)",
                                    t_step.elapsed().as_secs_f64() * 1e3,
                                    t_ipc.elapsed().as_secs_f64() * 1e3,
                                );
                            }
                        }
                        for (b, &(id, val)) in picks.iter().enumerate() {
                            if val > best_val[b] || (val == best_val[b] && id < best_id[b]) {
                                best_val[b] = val;
                                best_id[b] = id;
                            }
                        }
                    }
                    return Ok(best_id);
                }
                other => return Err(format!("unexpected worker op {other:#x} during step")),
            }
        }
    }

    /// Runs one lossless 3-layer DSpark MTP draft-verify-commit cycle.
    pub fn step_spec_decode(
        &mut self,
        slot: usize,
        seed_tok: u32,
        pos: usize,
    ) -> Result<(Vec<u32>, usize, u32), String> {
        let dim = self.cfg.dim;
        let k_blk = self.mtp_steps.clamp(1, self.cfg.dspark_block_size);
        let mrank = self.cfg.dspark_markov_rank;
        let noise_tok = self.cfg.dspark_noise_token_id;
        let seed_emb = &self.embed[(seed_tok as usize) * dim..(seed_tok as usize + 1) * dim];
        let noise_emb = &self.embed[(noise_tok as usize) * dim..(noise_tok as usize + 1) * dim];
        let draft_msg = encode_mtp_draft_req(slot as u32, (pos - 1) as u32, seed_emb, noise_emb);
        for rh in &self.ranks {
            rh.ctx.make_current()?;
            rh.ctx.worker_send_framed(rh.pid, &draft_msg)?;
        }
        self.pump_until_ready()?;

        // Five sequential NPU Markov head steps.
        let mut drafts = Vec::with_capacity(k_blk);
        let mut prev_tok = seed_tok;
        for step_i in 0..k_blk {
            let m_emb = {
                let heads = self.dspark_heads.as_ref().ok_or("MTP not enabled")?;
                let off = (prev_tok as usize) * mrank;
                heads.markov_embed[off..off + mrank].to_vec()
            };
            let m_msg = encode_mtp_markov_req(step_i as u32, &m_emb);
            for rh in &self.ranks {
                rh.ctx.make_current()?;
                rh.ctx.worker_send_framed(rh.pid, &m_msg)?;
            }
            let picked = self.pump_until_picks(1, 0, Instant::now(), Instant::now(), 0.0)?[0];
            drafts.push(picked);
            prev_tok = picked;
        }

        // Snapshot host Engram hasher length before 6-token target verification.
        let eng_len_before = self
            .hashers
            .get(slot)
            .and_then(|o| o.as_ref())
            .map_or(0, NgramHasher::len);
        let mut verify_entries = Vec::with_capacity(k_blk + 1);
        verify_entries.push((slot, seed_tok, pos));
        for (i, &dt) in drafts.iter().enumerate() {
            verify_entries.push((slot, dt, pos + 1 + i));
        }
        let target_preds = self.run_step_op(&verify_entries, true)?;
        let (n_acc, emitted, next_tok) = dspark_verify_greedy(&drafts, &target_preds);

        // Roll back Engram hasher to accepted token count.
        if let Some(Some(h)) = self.hashers.get_mut(slot) {
            h.truncate(eng_len_before + n_acc + 1);
        }
        let commit_msg = encode_mtp_commit(slot as u32, pos as u32, n_acc as u32);
        for rh in &self.ranks {
            rh.ctx.make_current()?;
            rh.ctx.worker_send_framed(rh.pid, &commit_msg)?;
        }
        self.pump_until_ready()?;
        Ok((emitted, n_acc, next_tok))
    }

    /// Stops all four workers cleanly and frees CMM.
    pub fn shutdown(&mut self) {
        for rh in &mut self.ranks {
            if rh.pid != 0 && rh.ctx.make_current().is_ok() {
                let _ = rh.ctx.worker_send_framed(rh.pid, &[MSG_SHUTDOWN]);
            }
        }
        for rh in &mut self.ranks {
            if rh.pid != 0 && rh.ctx.make_current().is_ok() {
                let _ = rh.ctx.worker_recv_framed(rh.pid);
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        for rh in &mut self.ranks {
            if rh.ctx.make_current().is_ok() {
                if rh.pid != 0 {
                    let _ = rh.ctx.kill_worker(rh.pid);
                    rh.pid = 0;
                }
                rh.slabs.clear();
            }
        }
    }
}

impl Drop for Ds41TurboCluster {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[allow(clippy::too_many_arguments)]
fn load_and_spawn_rank(
    rt: Arc<AxclRuntime>,
    st: Arc<StDir>,
    cfg: Ds41Config,
    final_norm: Arc<Vec<f32>>,
    cfg_msg: Arc<Vec<u8>>,
    rank: usize,
    dev_id: i32,
    worker_bin: &str,
    cache_dir: &str,
    worker_threads: usize,
    use_mtp: bool,
) -> Result<RankHandle, String> {
    let t_r = Instant::now();
    let world = 4usize;
    let ctx = rt.create_context(dev_id)?;
    ctx.make_current()?;
    if let Ok((free, total)) = ctx.cmm_info() {
        eprintln!(
            "[rank {rank} dev {dev_id}] CMM free {:.1}/{:.1} GiB",
            free as f64 / 1_073_741_824.0,
            total as f64 / 1_073_741_824.0
        );
    }

    let mut slabs: Vec<AxclDevBuf> = Vec::new();
    let mut phy_layers = Vec::with_capacity(cfg.n_layers);
    let mut cpu_layers = Vec::with_capacity(cfg.n_layers);
    let n_total_exp = cfg.n_routed_experts + 1;
    let total_slices = tp4_total_slices(n_total_exp, rank, world, DS41_INNER_RAW);
    let n_local_heads = cfg.n_heads / world;
    let mut host_exp_slab = vec![0u8; total_slices * SPLIT_SLICE_BYTES];
    for l in 0..cfg.n_layers {
        let p = format!("layers.{l}");
        let mut pack = SlabPacker::new(96 * 1024 * 1024);
        let wq_a_o = pack.add_mxfp8(
            &st,
            &format!("{p}.attn.wq_a"),
            0,
            DS41_Q_RANK_RAW,
            0,
            DS41_HIDDEN,
            DS41_Q_RANK_RAW,
            DS41_HIDDEN,
        )?;
        let q_r0 = rank * DS41_Q_TP4;
        let wq_b_o = pack.add_mxfp8(
            &st,
            &format!("{p}.attn.wq_b"),
            q_r0,
            q_r0 + DS41_Q_TP4,
            0,
            DS41_Q_RANK_RAW,
            DS41_Q_TP4,
            DS41_Q_RANK_RAW,
        )?;
        let wkv_o = pack.add_mxfp8(
            &st,
            &format!("{p}.attn.wkv"),
            0,
            DS41_KV_DIM,
            0,
            DS41_HIDDEN,
            DS41_KV_DIM,
            DS41_HIDDEN,
        )?;
        let wo_a_r0 = rank * DS41_O_TP4_IN;
        let wo_a_o = vec![pack.add_mxfp8(
            &st,
            &format!("{p}.attn.wo_a"),
            wo_a_r0,
            wo_a_r0 + DS41_O_TP4_IN,
            0,
            DS41_O_GRP_IN,
            DS41_O_TP4_IN,
            DS41_O_GRP_IN,
        )?];
        let ob_c0 = rank * DS41_O_TP4_IN;
        let wo_b_o = pack.add_mxfp8(
            &st,
            &format!("{p}.attn.wo_b"),
            0,
            DS41_HIDDEN,
            ob_c0,
            ob_c0 + DS41_O_TP4_IN,
            DS41_HIDDEN,
            DS41_O_TP4_IN,
        )?;
        let (comp_wkv_o, comp_wgate_o, comp_norm) = if cfg.is_kv_source(l) {
            let cp = format!("{p}.attn.compressor");
            let w1 = pack.add_mxfp8(
                &st,
                &format!("{cp}.wkv"),
                0,
                DS41_KV_DIM,
                0,
                DS41_HIDDEN,
                DS41_KV_DIM,
                DS41_HIDDEN,
            )?;
            let wg = if cfg.compress_ratios[l] > 1 {
                Some(pack.add_mxfp8(
                    &st,
                    &format!("{cp}.wgate"),
                    0,
                    DS41_KV_DIM,
                    0,
                    DS41_HIDDEN,
                    DS41_KV_DIM,
                    DS41_HIDDEN,
                )?)
            } else {
                None
            };
            (
                Some(w1),
                wg,
                Some(st.read_f32(&format!("{cp}.norm.weight"), 0, 0)?),
            )
        } else {
            (None, None, None)
        };
        let (idx_wq_o, idx_wp, idx_wk, idx_kn) = if cfg.is_index_source(l) {
            let ip = format!("{p}.attn.indexer");
            let wq = pack.add_mxfp8(
                &st,
                &format!("{ip}.wq_b"),
                0,
                DS41_IDX_OUT,
                0,
                DS41_Q_RANK_RAW,
                DS41_IDX_OUT,
                DS41_Q_RANK_PAD,
            )?;
            let wp = st.read_f32(&format!("{ip}.weights_proj.weight"), 0, 0)?;
            let (wk, kn) = if cfg.is_kv_source(l) {
                (
                    Some(st.read_f32(&format!("{ip}.wk.weight"), 0, 0)?),
                    Some(st.read_f32(&format!("{ip}.k_norm.weight"), 0, 0)?),
                )
            } else {
                (None, None)
            };
            (Some(wq), Some(wp), wk, kn)
        } else {
            (None, None, None, None)
        };
        let mut eng_wkv_o = Vec::new();
        let (mut eng_q, mut eng_k) = (Vec::new(), Vec::new());
        if cfg.engram_slot(l).is_some() {
            let ep = format!("{p}.engram");
            for ch in 0..DS41_ENGRAM_CHUNKS {
                let r0 = ch * DS41_ENGRAM_CHUNK;
                eng_wkv_o.push(pack.add_mxfp8(
                    &st,
                    &format!("{ep}.wkv"),
                    r0,
                    r0 + DS41_ENGRAM_CHUNK,
                    0,
                    DS41_ENGRAM_IN,
                    DS41_ENGRAM_CHUNK,
                    DS41_ENGRAM_IN,
                )?);
            }
            eng_q = st.read_f32(&format!("{ep}.q_weight"), 0, 0)?;
            eng_k = st.read_f32(&format!("{ep}.k_weight"), 0, 0)?;
        }
        let hc_attn_o = pack.add_hc_bf16(&st, &format!("{p}.hc_attn_fn"))?;
        let hc_ffn_o = pack.add_hc_bf16(&st, &format!("{p}.hc_ffn_fn"))?;
        let gate_proj_o = pack.add_proj(
            &st,
            &format!("{p}.ffn.gate"),
            0,
            cfg.n_routed_experts,
            0,
            DS41_HIDDEN,
            DS41_KV_DIM,
            DS41_HIDDEN,
        )?;
        let proj_slab = pack.upload(&ctx)?;
        let pb = proj_slab.dev_pa;
        slabs.push(proj_slab);

        let exp_slab_dev = ctx.alloc_with_pa(total_slices * SPLIT_SLICE_BYTES, false)?;
        let (s_gate, s_up, s_down) = pack_layer_experts_parallel(
            &st,
            &p,
            cfg.n_routed_experts,
            rank,
            world,
            DS41_HIDDEN,
            DS41_INNER_RAW,
            &mut host_exp_slab,
        )?;
        ctx.h2d(&exp_slab_dev, &host_exp_slab)?;

        phy_layers.push(PhyLayer {
            wq_a: rel_mxfp8(pb, wq_a_o),
            wq_b: rel_mxfp8(pb, wq_b_o),
            wkv: rel_mxfp8(pb, wkv_o),
            wo_a: wo_a_o.into_iter().map(|o| rel_mxfp8(pb, o)).collect(),
            wo_b: rel_mxfp8(pb, wo_b_o),
            comp_wkv: comp_wkv_o.map(|o| rel_mxfp8(pb, o)),
            comp_wgate: comp_wgate_o.map(|o| rel_mxfp8(pb, o)),
            idx_wq: idx_wq_o.map(|o| rel_mxfp8(pb, o)),
            eng_wkv: eng_wkv_o.into_iter().map(|o| rel_mxfp8(pb, o)).collect(),
            hc_attn_proj: rel_mxfp8(pb, hc_attn_o),
            hc_ffn_proj: rel_mxfp8(pb, hc_ffn_o),
            gate_proj: rel_proj(pb, gate_proj_o),
            shared_gu: PhyProj::default(),
            shared_dn: PhyProj::default(),
            shared_s_gate: 0.0,
            shared_s_up: 0.0,
            shared_s_down: 0.0,
            exp_gu_w: exp_slab_dev.dev_pa,
            exp_gu_s: 0,
            exp_dn_w: 0,
            exp_dn_s: 0,
            exp_s_gate: s_gate,
            exp_s_up: s_up,
            exp_s_down: s_down,
        });
        slabs.push(exp_slab_dev);

        let hc_as = st.read_f32(&format!("{p}.hc_attn_scale"), 0, 0)?;
        let hc_fs = st.read_f32(&format!("{p}.hc_ffn_scale"), 0, 0)?;
        let sink_all = st.read_f32(&format!("{p}.attn.attn_sink"), 0, 0)?;
        cpu_layers.push(CpuLayer {
            layer_idx: l as u32,
            hc_attn_fn: Vec::new(),
            hc_attn_base: st.read_f32(&format!("{p}.hc_attn_base"), 0, 0)?,
            hc_attn_scale: [hc_as[0], hc_as[1], hc_as[2]],
            hc_ffn_fn: Vec::new(),
            hc_ffn_base: st.read_f32(&format!("{p}.hc_ffn_base"), 0, 0)?,
            hc_ffn_scale: [hc_fs[0], hc_fs[1], hc_fs[2]],
            attn_norm: st.read_f32(&format!("{p}.attn_norm.weight"), 0, 0)?,
            ffn_norm: st.read_f32(&format!("{p}.ffn_norm.weight"), 0, 0)?,
            q_norm: st.read_f32(&format!("{p}.attn.q_norm.weight"), 0, 0)?,
            kv_norm: st.read_f32(&format!("{p}.attn.kv_norm.weight"), 0, 0)?,
            attn_sink: sink_all[rank * n_local_heads..(rank + 1) * n_local_heads].to_vec(),
            comp_norm,
            idx_wp,
            idx_wk,
            idx_kn,
            eng_q,
            eng_k,
            gate_w: Vec::new(),
            gate_bias: st.read_f32(&format!("{p}.ffn.gate.bias"), 0, 0)?,
        });
        if rank == 0 && ((l + 1).is_multiple_of(8) || l + 1 == cfg.n_layers) {
            eprintln!(
                "[rank 0] HDMA loaded layer {}/{} ({:.1}s)",
                l + 1,
                cfg.n_layers,
                t_r.elapsed().as_secs_f64()
            );
        }
    }

    let mut lm_pack = SlabPacker::new(128 * 1024 * 1024);
    let v_base = rank * DS41_VOCAB_TP4_RAW;
    let mut lm_offs = Vec::with_capacity(DS41_VOCAB_CHUNKS);
    for ch in 0..DS41_VOCAB_CHUNKS {
        let r0 = v_base + ch * DS41_VOCAB_CHUNK;
        let r1 = (r0 + DS41_VOCAB_CHUNK).min(v_base + DS41_VOCAB_TP4_RAW);
        lm_offs.push(lm_pack.add_proj(
            &st,
            "head",
            r0,
            r1,
            0,
            DS41_HIDDEN,
            DS41_VOCAB_CHUNK,
            DS41_HIDDEN,
        )?);
    }
    let lm_slab = lm_pack.upload(&ctx)?;
    let lm_head = lm_offs
        .into_iter()
        .map(|o| rel_proj(lm_slab.dev_pa, o))
        .collect();
    slabs.push(lm_slab);

    let mtp_loaded = if use_mtp {
        let res = load_mtp_for_rank(&ctx, &st, &cfg, rank, world, &mut slabs)?;
        if rank == 0 {
            eprintln!(
                "[rank 0] HDMA loaded 3-layer DSpark MTP ({:.1}s)",
                t_r.elapsed().as_secs_f64()
            );
        }
        Some(res)
    } else {
        None
    };

    let r_str = rank.to_string();
    let t_str = worker_threads.to_string();
    let args = [
        "--rank",
        r_str.as_str(),
        "--world-size",
        "4",
        "--threads",
        t_str.as_str(),
        "--cache-dir",
        cache_dir,
    ];
    let pid = ctx.exec_worker(worker_bin, &args)?;
    ctx.worker_send_framed(pid, &cfg_msg)?;
    let manifest_bytes = encode_manifest(&PhyManifest {
        layers: phy_layers,
        lm_head,
    });
    ctx.worker_send_framed(pid, &manifest_bytes)?;
    for cl in &cpu_layers {
        ctx.worker_send_framed(pid, &encode_cpu_layer(cl))?;
    }
    ctx.worker_send_framed(pid, &encode_cpu_final(&final_norm))?;
    if let Some(lm) = mtp_loaded {
        ctx.worker_send_framed(pid, &encode_mtp_manifest(&lm.manifest))?;
        for cl in &lm.cpu_layers {
            ctx.worker_send_framed(pid, &encode_mtp_cpu_layer(cl))?;
        }
        ctx.worker_send_framed(pid, &encode_mtp_cpu_meta(&lm.main_norm, &lm.final_norm))?;
    }
    ctx.worker_send_framed(pid, &[MSG_WEIGHTS_DONE])?;
    Ok(RankHandle { slabs, pid, ctx })
}

/// Maps batch size to a compiled resident tier.
pub(crate) fn batch_tier(n: usize, max_batch: usize) -> usize {
    if n <= 1 || max_batch <= 1 {
        DS41_B1_BATCH
    } else if n <= DS41_B2_BATCH || max_batch <= DS41_B2_BATCH {
        DS41_B2_BATCH
    } else if n <= DS41_B4_BATCH || max_batch <= DS41_B4_BATCH {
        DS41_B4_BATCH
    } else if n <= DS41_B8_BATCH || max_batch <= DS41_B8_BATCH {
        DS41_B8_BATCH
    } else {
        DS41_B16_BATCH
    }
}
