//! Direct AMD x86_64 host orchestrator + resident OpenAI HTTP.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tessera_ax8860_glm53::axcl::{
    AxclDevBuf, AxclHostRuntime, HOST_UW_OP_ALLREDUCE_BF16, HOST_UW_OP_ALLREDUCE_F32,
    HOST_UW_OP_ARGMAX, HOST_UW_OP_BARRIER, HOST_UW_OP_C2C_HELLO, reduce_bf16_slices,
    reduce_f32_slices,
};
use tessera_ax8860_glm53::doorbell::{
    GLM53_DENSE_INNER_PAD, GLM53_DENSE_INNER_RAW, GLM53_HIDDEN, GLM53_KV_A_RAW, GLM53_O_TP4_IN,
    GLM53_Q_A_KV_A_PAD, GLM53_Q_LATENT, GLM53_Q_TP4, GLM53_VOCAB_CHUNK, GLM53_VOCAB_CHUNKS,
    MAIXBLADE_RING_DEVS,
};
use tessera_ax8860_glm53::http::{GenResult, serve_openai_http};
use tessera_ax8860_glm53::ops::to_bf16 as f32_to_bf16;
use tessera_ax8860_glm53::protocol::{
    CpuTensorKind, MSG_CONFIG, MSG_PHY_MANIFEST, MSG_READY, MSG_RESET, MSG_SHUTDOWN, MSG_STEP_REQ,
    MSG_STEP_RESP, MSG_WEIGHTS_DONE, PhyProjDesc, SlabKind, decode_error, encode_phy_proj,
    write_bytes, write_cpu_bf16, write_cpu_f32, write_u8, write_u32,
};
use tessera_ax8860_glm53::streamer::{
    DEFAULT_HTTP_CONNS, DEFAULT_MODELSCOPE_REPO, DEFAULT_PREFETCH, DEFAULT_STAGE_DIR, ShardSink,
    StreamSource, stream_glm53,
};
use tessera_ax8860_glm53::tokenizer::Glm53Tokenizer;
use tessera_ax8860_glm53::weights::{
    EXPERT_DN_S_BYTES, EXPERT_DN_W_BYTES, EXPERT_GU_S_BYTES, EXPERT_GU_W_BYTES,
    GLM53_TOTAL_EXPERT_SLOTS, Glm53Config,
};

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_stop_signal(_sig: libc::c_int) {
    STOP_REQUESTED.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
fn install_signal_handlers() {
    unsafe {
        libc::signal(
            libc::SIGINT,
            handle_stop_signal as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGTERM,
            handle_stop_signal as *const () as libc::sighandler_t,
        );
    }
}

struct DevProj {
    w: AxclDevBuf,
    s: AxclDevBuf,
    f: AxclDevBuf,
}

impl DevProj {
    fn alloc(
        rt: &AxclHostRuntime,
        idx: usize,
        pad_rows: usize,
        pad_k: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            w: AxclDevBuf::alloc(rt, idx, pad_rows * (pad_k / 2), true)?,
            s: AxclDevBuf::alloc(rt, idx, pad_rows * (pad_k.next_multiple_of(512) / 16), true)?,
            f: AxclDevBuf::alloc(rt, idx, pad_rows * 2, true)?,
        })
    }

    fn write_rows(
        &self,
        row_off: usize,
        rows: usize,
        pad_k: usize,
        w_src: &[u8],
        s_src: &[u8],
        gs: f32,
    ) -> Result<(), String> {
        let ws = pad_k / 2;
        let ss = pad_k.next_multiple_of(512) / 16;
        self.w.copy_h2d_at(row_off * ws, w_src)?;
        self.s.copy_h2d_at(row_off * ss, s_src)?;
        let bf = f32_to_bf16(gs).to_le_bytes();
        let mut fb = vec![0u8; rows * 2];
        for r in 0..rows {
            fb[2 * r] = bf[0];
            fb[2 * r + 1] = bf[1];
        }
        self.f.copy_h2d_at(row_off * 2, &fb)
    }

    fn desc(&self) -> PhyProjDesc {
        PhyProjDesc {
            phy_w: self.w.phy,
            phy_s: self.s.phy,
            phy_f: self.f.phy,
        }
    }
}

struct DevMoeArena {
    gu_w: AxclDevBuf,
    gu_s: AxclDevBuf,
    dn_w: AxclDevBuf,
    dn_s: AxclDevBuf,
    s_gate: Vec<f32>,
    s_up: Vec<f32>,
    s_down: Vec<f32>,
}

enum DevFfn {
    Dense { gu: DevProj, dn: DevProj },
    Moe(DevMoeArena),
}

struct DevLayer {
    q_a_kv_a: DevProj,
    q_b: DevProj,
    o_proj: DevProj,
    idx_wq: Option<DevProj>,
    ffn: DevFfn,
}

struct DevRankBank {
    layers: Vec<DevLayer>,
    lm_head: Vec<DevProj>,
    cpu_msgs: Vec<Vec<u8>>,
}

struct AxclHdmaSink<'a> {
    rt: &'a AxclHostRuntime,
    cfg_json: String,
    cfg: Glm53Config,
    tokenizer: Option<Glm53Tokenizer>,
    banks: Vec<DevRankBank>,
    embed: Vec<u16>,
    hdma_bytes: u64,
}

impl<'a> AxclHdmaSink<'a> {
    fn new(rt: &'a AxclHostRuntime) -> Self {
        Self {
            rt,
            cfg_json: String::new(),
            cfg: Glm53Config::default(),
            tokenizer: None,
            banks: Vec::new(),
            embed: Vec::new(),
            hdma_bytes: 0,
        }
    }

    fn encode_manifest(&self, rank: usize) -> Vec<u8> {
        let bank = &self.banks[rank];
        let mut out = Vec::with_capacity(256 * 1024);
        out.push(MSG_PHY_MANIFEST);
        for lw in &bank.layers {
            encode_phy_proj(&mut out, lw.q_a_kv_a.desc());
            encode_phy_proj(&mut out, lw.q_b.desc());
            encode_phy_proj(&mut out, lw.o_proj.desc());
            if let Some(ix) = &lw.idx_wq {
                out.push(1);
                encode_phy_proj(&mut out, ix.desc());
            } else {
                out.push(0);
            }
            match &lw.ffn {
                DevFfn::Dense { gu, dn } => {
                    encode_phy_proj(&mut out, gu.desc());
                    encode_phy_proj(&mut out, dn.desc());
                }
                DevFfn::Moe(a) => {
                    out.extend_from_slice(&a.gu_w.phy.to_le_bytes());
                    out.extend_from_slice(&a.gu_s.phy.to_le_bytes());
                    out.extend_from_slice(&a.dn_w.phy.to_le_bytes());
                    out.extend_from_slice(&a.dn_s.phy.to_le_bytes());
                    for &v in &a.s_gate {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    for &v in &a.s_up {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    for &v in &a.s_down {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        for ch in &bank.lm_head {
            encode_phy_proj(&mut out, ch.desc());
        }
        out
    }
}

impl ShardSink for AxclHdmaSink<'_> {
    fn on_config(&mut self, cfg_json: &str, cfg: &Glm53Config) -> Result<(), String> {
        self.cfg_json = cfg_json.to_string();
        self.cfg = cfg.clone();
        self.banks.clear();
        for r in 0..4 {
            let dev_id = self.rt.dev_ids[r];
            let mut layers = Vec::with_capacity(cfg.n_layers);
            for l in 0..cfg.n_layers {
                let idx_wq = if cfg.indexes(l) {
                    Some(DevProj::alloc(self.rt, r, GLM53_Q_TP4, GLM53_Q_LATENT)?)
                } else {
                    None
                };
                let ffn = if l < cfg.dense_layers {
                    DevFfn::Dense {
                        gu: DevProj::alloc(self.rt, r, 2 * GLM53_DENSE_INNER_PAD, GLM53_HIDDEN)?,
                        dn: DevProj::alloc(self.rt, r, GLM53_HIDDEN, GLM53_DENSE_INNER_PAD)?,
                    }
                } else {
                    DevFfn::Moe(DevMoeArena {
                        gu_w: AxclDevBuf::alloc(
                            self.rt,
                            r,
                            GLM53_TOTAL_EXPERT_SLOTS * EXPERT_GU_W_BYTES,
                            false,
                        )?,
                        gu_s: AxclDevBuf::alloc(
                            self.rt,
                            r,
                            GLM53_TOTAL_EXPERT_SLOTS * EXPERT_GU_S_BYTES,
                            false,
                        )?,
                        dn_w: AxclDevBuf::alloc(
                            self.rt,
                            r,
                            GLM53_TOTAL_EXPERT_SLOTS * EXPERT_DN_W_BYTES,
                            false,
                        )?,
                        dn_s: AxclDevBuf::alloc(
                            self.rt,
                            r,
                            GLM53_TOTAL_EXPERT_SLOTS * EXPERT_DN_S_BYTES,
                            false,
                        )?,
                        s_gate: vec![0.0; GLM53_TOTAL_EXPERT_SLOTS],
                        s_up: vec![0.0; GLM53_TOTAL_EXPERT_SLOTS],
                        s_down: vec![0.0; GLM53_TOTAL_EXPERT_SLOTS],
                    })
                };
                layers.push(DevLayer {
                    q_a_kv_a: DevProj::alloc(self.rt, r, GLM53_Q_A_KV_A_PAD, GLM53_HIDDEN)?,
                    q_b: DevProj::alloc(self.rt, r, GLM53_Q_TP4, GLM53_Q_LATENT)?,
                    o_proj: DevProj::alloc(self.rt, r, GLM53_HIDDEN, GLM53_O_TP4_IN)?,
                    idx_wq,
                    ffn,
                });
            }
            let mut lm_head = Vec::with_capacity(GLM53_VOCAB_CHUNKS);
            for _ in 0..GLM53_VOCAB_CHUNKS {
                lm_head.push(DevProj::alloc(self.rt, r, GLM53_VOCAB_CHUNK, GLM53_HIDDEN)?);
            }
            let (free, total) = self.rt.cmm_info(r)?;
            eprintln!(
                "ax8860_glm53_host: dev {dev_id} CMM allocated ({:.2} GiB free / {:.2} GiB total, {} layers)",
                free as f64 / (1024.0 * 1024.0 * 1024.0),
                total as f64 / (1024.0 * 1024.0 * 1024.0),
                cfg.n_layers
            );
            self.banks.push(DevRankBank {
                layers,
                lm_head,
                cpu_msgs: Vec::new(),
            });
        }
        Ok(())
    }

    fn on_tokenizer(&mut self, tok_json: &str) -> Result<(), String> {
        match Glm53Tokenizer::from_json(tok_json) {
            Ok(tok) => {
                eprintln!("ax8860_glm53_host: loaded tokenizer.json");
                self.tokenizer = Some(tok);
            }
            Err(e) => {
                eprintln!("ax8860_glm53_host: warning: tokenizer.json parse failed ({e})");
            }
        }
        Ok(())
    }

    fn on_nvfp4_slab(
        &mut self,
        rank: usize,
        kind: SlabKind,
        layer: usize,
        sub_idx: usize,
        gs: f32,
        w: &[u8],
        s: &[u8],
    ) -> Result<(), String> {
        let bank = &mut self.banks[rank];
        self.hdma_bytes += (w.len() + s.len()) as u64;
        if kind == SlabKind::LmHeadChunk {
            return bank.lm_head[sub_idx].write_rows(0, GLM53_VOCAB_CHUNK, GLM53_HIDDEN, w, s, gs);
        }
        if layer >= bank.layers.len() {
            return Ok(());
        }
        let lw = &mut bank.layers[layer];
        match kind {
            SlabKind::Qa => lw
                .q_a_kv_a
                .write_rows(0, GLM53_Q_LATENT, GLM53_HIDDEN, w, s, gs),
            SlabKind::Kva => {
                lw.q_a_kv_a
                    .write_rows(GLM53_Q_LATENT, GLM53_KV_A_RAW, GLM53_HIDDEN, w, s, gs)
            }
            SlabKind::Qb => lw.q_b.write_rows(0, GLM53_Q_TP4, GLM53_Q_LATENT, w, s, gs),
            SlabKind::OProj => lw
                .o_proj
                .write_rows(0, GLM53_HIDDEN, GLM53_O_TP4_IN, w, s, gs),
            SlabKind::IdxWq => {
                if let Some(ix) = lw.idx_wq.as_ref() {
                    ix.write_rows(0, GLM53_Q_TP4, GLM53_Q_LATENT, w, s, gs)?;
                }
                Ok(())
            }
            SlabKind::DenseGate => {
                let DevFfn::Dense { gu, .. } = &lw.ffn else {
                    return Err("DenseGate on MoE".into());
                };
                gu.write_rows(0, GLM53_DENSE_INNER_RAW, GLM53_HIDDEN, w, s, gs)
            }
            SlabKind::DenseUp => {
                let DevFfn::Dense { gu, .. } = &lw.ffn else {
                    return Err("DenseUp on MoE".into());
                };
                gu.write_rows(
                    GLM53_DENSE_INNER_PAD,
                    GLM53_DENSE_INNER_RAW,
                    GLM53_HIDDEN,
                    w,
                    s,
                    gs,
                )
            }
            SlabKind::DenseDown => {
                let DevFfn::Dense { dn, .. } = &lw.ffn else {
                    return Err("DenseDown on MoE".into());
                };
                dn.write_rows(0, GLM53_HIDDEN, GLM53_DENSE_INNER_PAD, w, s, gs)
            }
            SlabKind::ExpertGate | SlabKind::ExpertUp => {
                let DevFfn::Moe(a) = &mut lw.ffn else {
                    return Err("ExpertGate/Up on Dense".into());
                };
                let is_up = kind == SlabKind::ExpertUp;
                let hw = EXPERT_GU_W_BYTES / 2;
                let hs = EXPERT_GU_S_BYTES / 2;
                a.gu_w
                    .copy_h2d_at(sub_idx * EXPERT_GU_W_BYTES + usize::from(is_up) * hw, w)?;
                a.gu_s
                    .copy_h2d_at(sub_idx * EXPERT_GU_S_BYTES + usize::from(is_up) * hs, s)?;
                if is_up {
                    a.s_up[sub_idx] = gs;
                } else {
                    a.s_gate[sub_idx] = gs;
                }
                Ok(())
            }
            SlabKind::ExpertDown => {
                let DevFfn::Moe(a) = &mut lw.ffn else {
                    return Err("ExpertDown on Dense".into());
                };
                a.dn_w.copy_h2d_at(sub_idx * EXPERT_DN_W_BYTES, w)?;
                a.dn_s.copy_h2d_at(sub_idx * EXPERT_DN_S_BYTES, s)?;
                a.s_down[sub_idx] = gs;
                Ok(())
            }
            SlabKind::LmHeadChunk => unreachable!(),
        }
    }

    fn on_cpu_f32(
        &mut self,
        rank: usize,
        kind: CpuTensorKind,
        layer: usize,
        vals: &[f32],
    ) -> Result<(), String> {
        let mut msg = Vec::with_capacity(16 + vals.len() * 4);
        write_cpu_f32(&mut msg, kind, layer as u16, vals)?;
        self.banks[rank].cpu_msgs.push(msg);
        Ok(())
    }

    fn on_cpu_bf16(
        &mut self,
        rank: usize,
        kind: CpuTensorKind,
        layer: usize,
        vals: &[u16],
    ) -> Result<(), String> {
        let mut msg = Vec::with_capacity(16 + vals.len() * 2);
        write_cpu_bf16(&mut msg, kind, layer as u16, vals)?;
        self.banks[rank].cpu_msgs.push(msg);
        Ok(())
    }

    fn on_embed_tokens(&mut self, embed_bf16: Vec<u16>) -> Result<(), String> {
        self.embed = embed_bf16;
        Ok(())
    }

    fn finish_weights(&mut self) -> Result<(), String> {
        eprintln!(
            "ax8860_glm53_host: PCIe HDMA loaded {:.2} GiB across 4 chips",
            self.hdma_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        Ok(())
    }
}

/// RAII guard that guarantees 3-phase graceful `MSG_SHUTDOWN` across all.
struct WorkerGroup<'a> {
    rt: &'a AxclHostRuntime,
    pids: [Option<u32>; 4],
}

impl<'a> WorkerGroup<'a> {
    fn new(rt: &'a AxclHostRuntime) -> Self {
        Self {
            rt,
            pids: [None; 4],
        }
    }

    fn pids_all(&self) -> Result<[u32; 4], String> {
        let mut out = [0u32; 4];
        for (r, slot) in out.iter_mut().enumerate() {
            *slot = self.pids[r].ok_or_else(|| format!("worker rank {r} not launched"))?;
        }
        Ok(out)
    }

    fn shutdown(&mut self) {
        let active = std::mem::take(&mut self.pids);
        if active.iter().all(Option::is_none) {
            return;
        }
        // Phase 1: Broadcast MSG_SHUTDOWN to all surviving workers together.
        for (r, pid_opt) in active.iter().enumerate() {
            if let Some(pid) = *pid_opt {
                let _ = self.rt.worker_send_framed(r, pid, &[MSG_SHUTDOWN]);
            }
        }
        // Phase 2: Collect graceful stop_clean() ACKs with a bounded.
        let mut acked = [false; 4];
        for (r, pid_opt) in active.iter().enumerate() {
            if let Some(pid) = *pid_opt
                && let Ok(resp) = self.rt.worker_recv_framed_timeout(r, pid, 5_000)
                && resp.first().copied() == Some(MSG_SHUTDOWN)
            {
                acked[r] = true;
            }
        }
        // Phase 3: Give cleanly ACKed workers 100 ms to.
        std::thread::sleep(Duration::from_millis(100));
        for (r, pid_opt) in active.iter().enumerate() {
            if let Some(pid) = *pid_opt
                && !acked[r]
            {
                let _ = self.rt.kill_worker(r, pid);
            }
        }
    }
}

impl Drop for WorkerGroup<'_> {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn recv_checked(
    rt: &AxclHostRuntime,
    rank: usize,
    pid: u32,
    label: &str,
) -> Result<Vec<u8>, String> {
    let pkt = rt
        .worker_recv_framed(rank, pid)
        .map_err(|e| format!("rank {rank} (dev {}) during {label}: {e}", rt.dev_ids[rank]))?;
    if let Some(err_msg) = decode_error(&pkt) {
        return Err(format!(
            "worker rank {rank} (dev {}) error during {label}: {err_msg}",
            rt.dev_ids[rank]
        ));
    }
    Ok(pkt)
}

fn exchange_c2c_table(rt: &AxclHostRuntime, pids: &[u32; 4]) -> Result<(), String> {
    let mut table = Vec::with_capacity(4 * 29);
    let mut summary = Vec::with_capacity(4);
    for (r, &pid) in pids.iter().enumerate() {
        let pkt = recv_checked(rt, r, pid, "c2c_hello")?;
        if pkt.len() != 30 || pkt[0] != HOST_UW_OP_C2C_HELLO {
            return Err(format!("rank {r}: bad C2C hello len {}", pkt.len()));
        }
        let chip_id = u32::from_le_bytes(pkt[2..6].try_into().unwrap());
        let buf_phy = u64::from_le_bytes(pkt[6..14].try_into().unwrap());
        let sig_phy = u64::from_le_bytes(pkt[22..30].try_into().unwrap());
        summary.push(format!(
            "r{r}(dev{}=chip{chip_id} out={buf_phy:#x} sig={sig_phy:#x})",
            rt.dev_ids[r]
        ));
        table.extend_from_slice(&pkt[1..30]);
    }
    for (r, &pid) in pids.iter().enumerate() {
        rt.worker_send_framed(r, pid, &table)?;
    }
    eprintln!(
        "ax8860_glm53_host: exchanged 4-chip C2cRing RankInfo table: {}",
        summary.join(", ")
    );
    Ok(())
}

fn wait_workers_ready(rt: &AxclHostRuntime, pids: &[u32; 4]) -> Result<(), String> {
    let mut first_err: Option<String> = None;
    for (r, &pid) in pids.iter().enumerate() {
        match recv_checked(rt, r, pid, "worker_ready") {
            Ok(pkt) if pkt.first().copied() == Some(MSG_READY) => {}
            Ok(pkt) => {
                if first_err.is_none() {
                    first_err = Some(format!(
                        "rank {r} (dev {}): expected MSG_READY, got {:?}",
                        rt.dev_ids[r],
                        pkt.first()
                    ));
                }
            }
            Err(e) => {
                eprintln!("ax8860_glm53_host: {e}");
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }
    if let Some(e) = first_err {
        return Err(e);
    }
    eprintln!("ax8860_glm53_host: all 4 workers ready");
    Ok(())
}

fn reset_workers(rt: &AxclHostRuntime, pids: &[u32; 4]) -> Result<(), String> {
    for (r, &pid) in pids.iter().enumerate() {
        rt.worker_send_framed(r, pid, &[MSG_RESET])?;
    }
    for (r, &pid) in pids.iter().enumerate() {
        let ack = recv_checked(rt, r, pid, "reset")?;
        if ack.first().copied() != Some(MSG_RESET) {
            return Err(format!("rank {r}: bad reset ack {:?}", ack.first()));
        }
    }
    Ok(())
}

fn run_step_collective(
    rt: &AxclHostRuntime,
    pids: &[u32; 4],
    embed: &[u16],
    token_id: u32,
    pos: usize,
) -> Result<u32, String> {
    let off = (token_id as usize) * GLM53_HIDDEN;
    if off + GLM53_HIDDEN > embed.len() {
        return Err(format!("token_id {token_id} out of embed range"));
    }
    let mut row_bytes = vec![0u8; GLM53_HIDDEN * 2];
    for (i, &u) in embed[off..off + GLM53_HIDDEN].iter().enumerate() {
        let b = u.to_le_bytes();
        row_bytes[2 * i] = b[0];
        row_bytes[2 * i + 1] = b[1];
    }
    let mut req = Vec::with_capacity(16 + row_bytes.len());
    write_u8(&mut req, MSG_STEP_REQ)?;
    write_u32(&mut req, pos as u32)?;
    write_bytes(&mut req, &row_bytes)?;
    for (r, &pid) in pids.iter().enumerate() {
        rt.worker_send_framed(r, pid, &req)?;
    }

    let mut out_buf = vec![0u8; GLM53_HIDDEN * 4];
    loop {
        let mut pkts: Vec<Vec<u8>> = Vec::with_capacity(4);
        for (r, &pid) in pids.iter().enumerate() {
            pkts.push(recv_checked(rt, r, pid, "step")?);
        }
        match pkts[0][0] {
            HOST_UW_OP_ALLREDUCE_BF16 => {
                let n = u32::from_le_bytes(pkts[0][1..5].try_into().unwrap()) as usize;
                let slices: Vec<&[u8]> = pkts.iter().map(|p| &p[5..5 + n * 2]).collect();
                reduce_bf16_slices(&slices, &mut out_buf[..n * 2]);
                for (r, &pid) in pids.iter().enumerate() {
                    rt.worker_send_framed(r, pid, &out_buf[..n * 2])?;
                }
            }
            HOST_UW_OP_ALLREDUCE_F32 => {
                let n = u32::from_le_bytes(pkts[0][1..5].try_into().unwrap()) as usize;
                let slices: Vec<&[u8]> = pkts.iter().map(|p| &p[5..5 + n * 4]).collect();
                reduce_f32_slices(&slices, &mut out_buf[..n * 4]);
                for (r, &pid) in pids.iter().enumerate() {
                    rt.worker_send_framed(r, pid, &out_buf[..n * 4])?;
                }
            }
            HOST_UW_OP_ARGMAX => {
                let mut best_id = 0u32;
                let mut best_val = f32::NEG_INFINITY;
                for p in &pkts {
                    let id = u32::from_le_bytes(p[1..5].try_into().unwrap());
                    let val = f32::from_le_bytes(p[5..9].try_into().unwrap());
                    if val > best_val {
                        best_val = val;
                        best_id = id;
                    }
                }
                let mut resp = [0u8; 8];
                resp[0..4].copy_from_slice(&best_id.to_le_bytes());
                resp[4..8].copy_from_slice(&best_val.to_le_bytes());
                for (r, &pid) in pids.iter().enumerate() {
                    rt.worker_send_framed(r, pid, &resp)?;
                }
            }
            HOST_UW_OP_BARRIER => {
                for (r, &pid) in pids.iter().enumerate() {
                    rt.worker_send_framed(r, pid, &[1u8])?;
                }
            }
            MSG_STEP_RESP => {
                let tok = u32::from_le_bytes(pkts[0][1..5].try_into().unwrap());
                return Ok(tok);
            }
            other => return Err(format!("unexpected worker message op {other:#x}")),
        }
    }
}

fn generate_one(
    rt: &AxclHostRuntime,
    pids: &[u32; 4],
    sink: &AxclHdmaSink<'_>,
    input_ids: &[u32],
    max_tokens: usize,
) -> Result<GenResult, String> {
    if input_ids.is_empty() {
        return Err("empty input token list".into());
    }
    reset_workers(rt, pids)?;
    let t_pf = Instant::now();
    let mut next_tok = input_ids[0];
    let mut pos = 0usize;
    for &tid in input_ids {
        next_tok = run_step_collective(rt, pids, &sink.embed, tid, pos)?;
        pos += 1;
    }
    let prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;
    let mut out_ids = Vec::with_capacity(max_tokens);
    if max_tokens > 0 && !sink.cfg.is_eos(next_tok) {
        out_ids.push(next_tok);
    }
    let t_dec = Instant::now();
    for _ in 1..max_tokens {
        if sink.cfg.is_eos(next_tok) {
            break;
        }
        next_tok = run_step_collective(rt, pids, &sink.embed, next_tok, pos)?;
        pos += 1;
        if sink.cfg.is_eos(next_tok) {
            break;
        }
        out_ids.push(next_tok);
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;
    let dec_n = out_ids.len().saturating_sub(1);
    let tok_per_s = if dec_n > 0 {
        dec_n as f64 * 1e3 / decode_ms.max(1e-6)
    } else {
        0.0
    };
    let text = sink
        .tokenizer
        .as_ref()
        .map(|t| t.decode(&out_ids, true))
        .unwrap_or_default();
    Ok(GenResult {
        prompt_tokens: input_ids.len(),
        out_ids,
        text,
        prefill_ms,
        decode_ms,
        tok_per_s,
    })
}

fn run() -> Result<(), String> {
    #[cfg(unix)]
    install_signal_handlers();

    let raw: Vec<String> = std::env::args().collect();
    let mut repo = String::from(DEFAULT_MODELSCOPE_REPO);
    let mut base_url: Option<String> = None;
    let mut local_dir: Option<PathBuf> = None;
    let mut stage_dir = PathBuf::from(DEFAULT_STAGE_DIR);
    let mut worker_path = String::from("/tmp/ax8860_glm53");
    let mut comm_mode = String::from("c2c");
    let mut conns = DEFAULT_HTTP_CONNS;
    let mut prefetch = DEFAULT_PREFETCH;
    let mut prompt: Option<String> = None;
    let mut chat_mode = false;
    let mut token_ids: Option<Vec<u32>> = None;
    let mut serve_addr: Option<String> = None;
    let mut max_tokens = 32usize;
    let mut max_seq = 4096usize;
    let mut threads = 8usize;
    let mut max_layers: Option<usize> = None;
    let mut hdma_only = false;
    let mut devs = MAIXBLADE_RING_DEVS;

    let mut i = 1usize;
    while i < raw.len() {
        let next = |idx: &mut usize, fl: &str| -> Result<&str, String> {
            *idx += 1;
            raw.get(*idx)
                .map(String::as_str)
                .ok_or_else(|| format!("{fl} requires value"))
        };
        match raw[i].as_str() {
            "--repo" => repo = next(&mut i, "--repo")?.to_string(),
            "--base-url" => base_url = Some(next(&mut i, "--base-url")?.to_string()),
            "--local-dir" => local_dir = Some(PathBuf::from(next(&mut i, "--local-dir")?)),
            "--stage-dir" => stage_dir = PathBuf::from(next(&mut i, "--stage-dir")?),
            "--worker" => worker_path = next(&mut i, "--worker")?.to_string(),
            "--comm" => comm_mode = next(&mut i, "--comm")?.to_string(),
            "--conns" => {
                conns = next(&mut i, "--conns")?
                    .parse()
                    .map_err(|_| "bad --conns")?
            }
            "--prefetch" => {
                prefetch = next(&mut i, "--prefetch")?
                    .parse()
                    .map_err(|_| "bad --prefetch")?;
            }
            "--prompt" => prompt = Some(next(&mut i, "--prompt")?.to_string()),
            "--chat" => chat_mode = true,
            "--serve" => serve_addr = Some(next(&mut i, "--serve")?.to_string()),
            "--tokens" => {
                let s = next(&mut i, "--tokens")?;
                let mut ids = Vec::new();
                for t in s.split(',') {
                    if !t.is_empty() {
                        ids.push(t.trim().parse().map_err(|_| "bad --tokens")?);
                    }
                }
                token_ids = Some(ids);
            }
            "--max-tokens" => {
                max_tokens = next(&mut i, "--max-tokens")?
                    .parse()
                    .map_err(|_| "bad --max-tokens")?;
            }
            "--max-seq" => {
                max_seq = next(&mut i, "--max-seq")?
                    .parse()
                    .map_err(|_| "bad --max-seq")?;
            }
            "--threads" => {
                threads = next(&mut i, "--threads")?
                    .parse()
                    .map_err(|_| "bad --threads")?;
            }
            "--max-layers" => {
                max_layers = Some(
                    next(&mut i, "--max-layers")?
                        .parse()
                        .map_err(|_| "bad --max-layers")?,
                );
            }
            "--devs" => {
                let s_devs = next(&mut i, "--devs")?;
                let parsed: Vec<i32> = s_devs
                    .split(',')
                    .filter(|t| !t.is_empty())
                    .map(|t| t.trim().parse::<i32>().map_err(|_| "bad --devs"))
                    .collect::<Result<_, _>>()?;
                if parsed.len() != 4 {
                    return Err(
                        "--devs requires 4 comma-separated device IDs (e.g. 0,1,3,2)".into(),
                    );
                }
                devs.copy_from_slice(&parsed);
            }
            "--hdma-only" => hdma_only = true,
            "-h" | "--help" => {
                return Err(
                    "usage: ax8860_glm53_host [--repo Inferact/GLM-5.3-NVFP4 | --local-dir <dir>] [--conns 8] [--prefetch 2] [--max-layers N] [--comm host|c2c] [--worker /tmp/ax8860_glm53] [--prompt \"The capital of France is\"] [--chat] [--serve 127.0.0.1:18082] [--max-tokens 32]"
                        .into(),
                );
            }
            other => return Err(format!("unknown option: {other}")),
        }
        i += 1;
    }

    let t0 = Instant::now();
    let rt = AxclHostRuntime::init(&devs)?;
    let mut sink = AxclHdmaSink::new(&rt);
    let src = if let Some(dir) = local_dir {
        StreamSource::LocalDir(dir)
    } else if let Some(url) = base_url {
        StreamSource::Remote {
            base_url: url,
            stage_dir,
            conns: conns.max(1),
            prefetch: prefetch.max(1),
        }
    } else {
        StreamSource::modelscope(&repo, stage_dir, conns, prefetch)
    };
    stream_glm53(&src, max_layers, &mut sink)?;
    eprintln!(
        "ax8860_glm53_host: HDMA load complete in {:.2}s (layers={})",
        t0.elapsed().as_secs_f64(),
        sink.cfg.n_layers
    );
    if hdma_only {
        return Ok(());
    }

    let run_res = {
        let mut wg = WorkerGroup::new(&rt);
        for r in 0..4usize {
            let mut wargs = vec![
                String::from("--weights"),
                String::from("usrwork"),
                String::from("--comm"),
                comm_mode.clone(),
                String::from("--rank"),
                r.to_string(),
                String::from("--world-size"),
                String::from("4"),
                String::from("--max-seq"),
                max_seq.to_string(),
                String::from("--threads"),
                threads.to_string(),
            ];
            if let Some(lim) = max_layers {
                wargs.push(String::from("--max-layers"));
                wargs.push(lim.to_string());
            }
            let pid = rt.exec_worker(r, &worker_path, &wargs)?;
            wg.pids[r] = Some(pid);
            let mut cfg_msg = Vec::with_capacity(16 + sink.cfg_json.len());
            write_u8(&mut cfg_msg, MSG_CONFIG)?;
            write_bytes(&mut cfg_msg, sink.cfg_json.as_bytes())?;
            rt.worker_send_framed(r, pid, &cfg_msg)?;
            let manifest = sink.encode_manifest(r);
            rt.worker_send_framed(r, pid, &manifest)?;
            for msg in &sink.banks[r].cpu_msgs {
                rt.worker_send_framed(r, pid, msg)?;
            }
            rt.worker_send_framed(r, pid, &[MSG_WEIGHTS_DONE])?;
        }
        let pids = wg.pids_all()?;

        if comm_mode == "c2c" {
            exchange_c2c_table(&rt, &pids)?;
        }
        wait_workers_ready(&rt, &pids)?;

        // Always run one built-in / requested smoke prompt right.
        let init_ids = if let Some(ids) = token_ids {
            ids
        } else {
            let text = prompt.as_deref().unwrap_or("The capital of France is");
            match sink.tokenizer.as_ref() {
                Some(tok) if chat_mode => tok.encode_chat(&[("user".into(), text.into())]),
                Some(tok) => tok.encode(text),
                None => vec![154_820],
            }
        };
        let g = generate_one(&rt, &pids, &sink, &init_ids, max_tokens)?;
        println!(
            "Prompt tokens ({}): {:?}\nGenerated IDs: {:?}\nGenerated text: {:?}\nPrefill: {:.1} ms ({} tok) | Decode: {:.1} ms ({:.2} tok/s, {} tok)",
            g.prompt_tokens,
            init_ids,
            g.out_ids,
            g.text,
            g.prefill_ms,
            g.prompt_tokens,
            g.decode_ms,
            g.tok_per_s,
            g.out_ids.len().saturating_sub(1)
        );

        let serve_res = if let Some(ref addr) = serve_addr {
            serve_openai_http(
                addr,
                &repo,
                &comm_mode,
                sink.cfg.n_layers,
                sink.tokenizer.as_ref(),
                &STOP_REQUESTED,
                |ids, max_tok| generate_one(&rt, &pids, &sink, ids, max_tok),
            )
        } else {
            Ok(())
        };
        wg.shutdown();
        serve_res
    };
    drop(sink);
    drop(rt);
    run_res
}

fn main() -> Result<(), String> {
    run()
}
