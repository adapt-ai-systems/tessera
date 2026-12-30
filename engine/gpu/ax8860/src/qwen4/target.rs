//! Pure-OSS 40-layer Qwen4 resident B=8 verify + B=32 prefill runner.

#[cfg(feature = "ax8860")]
use super::dflash::{
    DFLASH_DRAFT_LEN, DFLASH_TAP_WIDTH, DFLASH_TARGETS, DflashDrafter, DflashPerf, DflashState,
    DflashTap,
};
#[cfg(feature = "ax8860")]
use super::doorbell::{
    B8_BATCH, B32_BATCH, CmmBuf, Doorbell, LM_CHUNKS, MAX_BATCH, QSA_CONTEXT, QSA_FLAGS,
    ResidentKnobs, qsa_flags, write_table,
};
#[cfg(feature = "ax8860")]
use super::gguf::{GgufFile, PleReader};
#[cfg(feature = "ax8860")]
use super::loader::{alloc_slice_cmm, load_layer};
#[cfg(feature = "ax8860")]
use super::math::{
    axpy_sumsq, bf16_to_f32_slice, dot_bf16, dot_f32, flush_range, norm_to_bf16, sigmoid,
};
#[cfg(feature = "ax8860")]
use super::pool::ThreadPool;
#[cfg(feature = "ax8860")]
use super::weights::{
    HcFused, LayerKind, LayerWeights, Qwen4Config, Qwen4State, ResLmHead, ResMixBlock, ResScratch,
    StepLayer,
};
#[cfg(feature = "ax8860")]
use std::path::{Path, PathBuf};
#[cfg(feature = "ax8860")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "ax8860")]
use std::time::Instant;
#[cfg(feature = "ax8860")]
use tessera_gpukit::ax8860::Context;

#[derive(Default, Clone, Debug)]
pub struct VerifyPerf {
    pub rounds: usize,
    pub total_tokens: usize,
    pub total_us: f64,
    pub ple_npu_us: f64,
    pub gdn_npu_us: f64,
    pub qsa_npu_us: f64,
    pub attn_out_us: f64,
    pub router_npu_us: f64,
    pub experts_npu_us: f64,
    pub lm_head_us: f64,
    pub embed_cpu_us: f64,
    pub ple_cpu_us: f64,
    pub hc_cpu_us: f64,
    pub qsa_cpu_us: f64,
    pub router_cpu_us: f64,
    pub gdn_commit_us: f64,
    pub accept_cpu_us: f64,
    pub npu_cmds: usize,
    pub cmd_gap_us: f64,
    pub cmd_gap_samples: usize,
    pub routed_counts: Vec<u16>,
    pub total_counts: Vec<u16>,
}

impl VerifyPerf {
    pub fn print_report(&self, label: &str, dump_router: bool) {
        if self.rounds == 0 {
            return;
        }
        let r = self.rounds as f64;
        let tot_ms = self.total_us / r / 1e3;
        let npu_ms = (self.ple_npu_us
            + self.gdn_npu_us
            + self.qsa_npu_us
            + self.attn_out_us
            + self.router_npu_us
            + self.experts_npu_us
            + self.lm_head_us)
            / r
            / 1e3;
        let cpu_ms = (self.embed_cpu_us
            + self.ple_cpu_us
            + self.hc_cpu_us
            + self.qsa_cpu_us
            + self.router_cpu_us
            + self.gdn_commit_us
            + self.accept_cpu_us)
            / r
            / 1e3;
        let gap = if self.cmd_gap_samples > 0 {
            self.cmd_gap_us / self.cmd_gap_samples as f64
        } else {
            0.0
        };
        println!(
            "\n=== Target Report ({label}, {} rounds, {} toks) ===",
            self.rounds, self.total_tokens
        );
        println!(
            "Total: {tot_ms:.3} ms/rnd (NPU={npu_ms:.3}, CPU={cpu_ms:.3}, cmds/rnd={:.1}, gap={gap:.2} us)",
            self.npu_cmds as f64 / r
        );
        for (name, us) in [
            ("NPU step+gdn_chain", self.gdn_npu_us),
            ("NPU qsa_in", self.qsa_npu_us),
            ("NPU qsa_attend+out", self.attn_out_us),
            ("NPU mix+router", self.router_npu_us),
            ("NPU experts", self.experts_npu_us),
            ("NPU lm_head", self.lm_head_us),
            ("NPU ple_kv", self.ple_npu_us),
            ("CPU gdn_commit", self.gdn_commit_us),
            ("CPU qsa_attn", self.qsa_cpu_us),
            ("CPU router+pack", self.router_cpu_us),
            ("CPU ple", self.ple_cpu_us),
            (
                "CPU hc+embed+misc",
                self.hc_cpu_us + self.embed_cpu_us + self.accept_cpu_us,
            ),
        ] {
            let ms = us / r / 1e3;
            if ms > 0.0005 {
                println!(
                    "  {name:<22} {ms:7.3} ms ({:5.1}%)",
                    100.0 * ms / tot_ms.max(1e-9)
                );
            }
        }
        if dump_router && !self.routed_counts.is_empty() {
            let mut sr = self.routed_counts.clone();
            sr.sort_unstable();
            let n = sr.len();
            let mean_r = sr.iter().map(|&x| f64::from(x)).sum::<f64>() / n as f64;
            let mean_t = self.total_counts.iter().map(|&x| f64::from(x)).sum::<f64>() / n as f64;
            println!(
                "Router distinct experts (n={n}): routed mean={mean_r:.2} p50={} p95={} max={} | +shared mean={mean_t:.2}",
                sr[n / 2],
                sr[(n * 95 / 100).min(n - 1)],
                sr[n - 1]
            );
        }
    }
}

#[cfg(feature = "ax8860")]
pub(super) struct VerifyLog {
    pub(super) slot_idx: usize,
    pub(super) stride: usize,
    pub(super) ple_backup: Vec<f32>,
    pub(super) ple_n_rows: usize,
    pub(super) ple_gvn: Vec<f32>,
}

#[cfg(feature = "ax8860")]
impl VerifyLog {
    fn new(cfg: &Qwen4Config, slot_idx: usize) -> Self {
        let hc_w = cfg.hc_count * cfg.hidden_size;
        let p_len = ((cfg.ple_conv_k - 1) * cfg.ple_dilation * hc_w).max(MAX_BATCH * hc_w);
        Self {
            slot_idx,
            stride: B8_BATCH,
            ple_backup: vec![0.0; p_len],
            ple_n_rows: 0,
            ple_gvn: vec![0.0; MAX_BATCH * hc_w],
        }
    }
}

#[cfg(feature = "ax8860")]
pub(super) struct PleScratch {
    pub(super) q_n: Vec<f32>,
    pub(super) gv: Vec<f32>,
    pub(super) gvn: Vec<f32>,
}

#[cfg(feature = "ax8860")]
pub struct TargetModel {
    // Doorbell drops first to stop NPU before CMM.
    pub(super) doorbell: Doorbell,
    pub cfg: Qwen4Config,
    pub(super) pool: ThreadPool,
    pub(super) scratch: ResScratch,
    pub(super) ple_sc: PleScratch,
    pub(super) ple_conv_t: Vec<f32>,
    pub(super) ple_reader: Option<PleReader>,
    pub(super) layers: Vec<LayerWeights>,
    pub(super) step_layers: Vec<StepLayer>,
    pub(super) final_mix: ResMixBlock,
    _final_norm: CmmBuf,
    pub(super) final_step: CmmBuf,
    _lm_head: ResLmHead,
    pub(super) lm_tables: Vec<CmmBuf>,
    pub(super) rope_cos: Vec<f32>,
    pub(super) rope_sin: Vec<f32>,
    dflash: Option<DflashDrafter>,
    pub(super) use_npu_step: bool,
    dflash_all_lm_chunks: bool,
}

#[cfg(feature = "ax8860")]
pub type GenerateOutput = (Vec<u32>, VerifyPerf, VerifyPerf, DflashPerf, f64, f64);

#[cfg(feature = "ax8860")]
impl TargetModel {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ctx: &Context,
        gguf: &GgufFile,
        cache_dir: Option<PathBuf>,
        threads: usize,
        proxy_layers: Option<usize>,
        knobs: ResidentKnobs,
        dflash_path: Option<&Path>,
        dflash_tap: DflashTap,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let mut cfg = Qwen4Config::from_gguf(gguf)?;
        if let Some(n) = proxy_layers {
            cfg.num_layers = n.min(cfg.num_layers);
            cfg.layer_types.truncate(cfg.num_layers);
            if cfg.ple_layer_idx.is_some_and(|idx| idx >= cfg.num_layers) {
                cfg.ple_layer_idx = None;
            }
        }
        let sc = ResScratch::new(ctx)?;
        let (h, hc, hc_w) = (
            cfg.hidden_size,
            cfg.hc_count,
            cfg.hc_count * cfg.hidden_size,
        );
        let nt = threads.max(1);
        let ple_reader = if cfg.ple_layer_idx.is_some() {
            Some(PleReader::from_gguf(gguf)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        let mut step_layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let (lw, sl) = load_layer(ctx, gguf, &cfg, &sc, i, nt)?;
            layers.push(lw);
            step_layers.push(sl);
            if (i + 1).is_multiple_of(8) || i + 1 == cfg.num_layers {
                eprintln!(
                    "  Loaded layer {}/{} ({:.1}s)",
                    i + 1,
                    cfg.num_layers,
                    t0.elapsed().as_secs_f64()
                );
            }
        }

        let final_hc = HcFused::from_gguf(
            ctx,
            gguf,
            "output_hc_down.weight",
            "output_hc_up.weight",
            hc,
            h,
            cfg.hc_lowrank,
            0,
            None,
            None,
            nt,
        )?;
        let final_mix = ResMixBlock::new(
            ctx,
            gguf.tensor_f32("output_hc_norm.weight")?,
            final_hc,
            sc.in_8192.phy,
            sc.hc_y.phy,
            0,
            sc.hc_parts.phy,
        )?;
        let final_norm = alloc_slice_cmm(ctx, &final_mix.norm)?;
        let mut final_step = CmmBuf::alloc_cached(ctx, 128)?;
        let fb = final_mix.hc.slab.phy;
        write_table(
            &mut final_step,
            &[
                sc.moe_y.phy,
                sc.gains_b.phy,
                final_norm.phy,
                sc.dummy_inj.phy,
                fb,
                fb + final_mix.hc.off_down_w as u64,
                fb + final_mix.hc.off_down_s as u64,
                fb + final_mix.hc.off_up_w as u64,
                fb + final_mix.hc.off_up_s as u64,
                sc.hyper_cmm.phy,
                sc.gains_a.phy,
                sc.hc_y.phy,
                sc.in_8192.phy,
                sc.gain_parts.phy,
                sc.hc_parts.phy,
            ],
        )?;

        let lm_head = ResLmHead::from_bf16(
            ctx,
            gguf.tensor_bf16("output.weight")?,
            cfg.vocab_size,
            h,
            nt,
        )?;
        let lm_chunks = lm_head.chunk_addrs(h);
        let mut lm_tables = Vec::with_capacity(LM_CHUNKS);
        for (c, &(wp, sp, fp)) in lm_chunks.iter().enumerate() {
            let mut tbl = CmmBuf::alloc_cached(ctx, 64)?;
            write_table(
                &mut tbl,
                &[sc.hc_y.phy, wp, sp, fp, sc.lm_out[c & 1].phy, 0],
            )?;
            lm_tables.push(tbl);
        }

        let (max_pos, half_rot) = (4096usize, cfg.rotary_dim / 2);
        let (mut rope_cos, mut rope_sin) = (
            vec![0.0f32; max_pos * half_rot],
            vec![0.0f32; max_pos * half_rot],
        );
        let inv_f: Vec<f32> = (0..half_rot)
            .map(|j| 1.0f32 / cfg.rope_theta.powf((2 * j) as f32 / cfg.rotary_dim as f32))
            .collect();
        for pos in 0..max_pos {
            for j in 0..half_rot {
                let ang = ((pos as f64 * f64::from(inv_f[j])) % std::f64::consts::TAU) as f32;
                (rope_sin[pos * half_rot + j], rope_cos[pos * half_rot + j]) = ang.sin_cos();
            }
        }

        let dflash = match dflash_path {
            Some(p) => Some(DflashDrafter::load(
                ctx,
                p,
                &lm_chunks,
                cfg.vocab_size,
                dflash_tap,
                nt,
            )?),
            None => None,
        };
        let doorbell = Doorbell::start(ctx, cache_dir, knobs)?;
        let mut ple_conv_t = Vec::new();
        if let Some(p_idx) = cfg.ple_layer_idx
            && let Some(ref pw) = layers[p_idx].ple
        {
            ple_conv_t.resize(cfg.ple_conv_k * hc_w, 0.0);
            for c in 0..hc_w {
                for t in 0..cfg.ple_conv_k {
                    ple_conv_t[t * hc_w + c] = pw.conv[c * cfg.ple_conv_k + t];
                }
            }
        }
        eprintln!(
            "Loaded Qwen4 resident engine ({}L, threads={nt}, dflash={}) in {:.2}s",
            cfg.num_layers,
            dflash.is_some(),
            t0.elapsed().as_secs_f64()
        );
        Ok(Self {
            doorbell,
            cfg,
            pool: ThreadPool::new(nt),
            scratch: sc,
            ple_sc: PleScratch {
                q_n: vec![0.0; MAX_BATCH * hc_w],
                gv: vec![0.0; MAX_BATCH * hc_w],
                gvn: vec![0.0; MAX_BATCH * hc_w],
            },
            ple_conv_t,
            ple_reader,
            layers,
            step_layers,
            final_mix,
            _final_norm: final_norm,
            final_step,
            _lm_head: lm_head,
            lm_tables,
            rope_cos,
            rope_sin,
            dflash,
            use_npu_step: knobs.use_npu_step,
            dflash_all_lm_chunks: knobs.dflash_all_lm_chunks,
        })
    }

    pub fn has_drafter(&self) -> bool {
        self.dflash.is_some()
    }

    fn zero_device_state(&self) {
        let mut ptrs: Vec<(usize, usize)> = Vec::with_capacity(80);
        for sl in &self.step_layers {
            for b in [&sl.gdn_st, &sl.gdn_chist, &sl.qsa_k, &sl.qsa_v]
                .into_iter()
                .flatten()
            {
                ptrs.push((b.vir as usize, b.size));
            }
        }
        self.pool.parallel(|tid, nt| {
            let mut idx = tid;
            while idx < ptrs.len() {
                let (p, len) = ptrs[idx];
                unsafe {
                    std::slice::from_raw_parts_mut(p as *mut u8, len).fill(0);
                    flush_range(p as *const u8, len);
                }
                idx += nt;
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn hc_cpu_norm(
        &self,
        n_rows: usize,
        add_buf: Option<&CmmBuf>,
        gains: &[[f32; 4]; MAX_BATCH],
        norm_w: &[f32],
    ) -> Result<(), String> {
        let (h, hc, hc_w, eps) = (
            self.cfg.hidden_size,
            self.cfg.hc_count,
            self.cfg.hc_count * self.cfg.hidden_size,
            self.cfg.eps,
        );
        let inv_h = (h as f32).recip();
        let add_addr = match add_buf {
            Some(b) => {
                b.inval_fast(n_rows * h * 2)?;
                b.vir as usize
            }
            None => 0,
        };
        let (hyp_a, in_a) = (
            self.scratch.hyper_cmm.vir as usize,
            self.scratch.in_8192.vir as usize,
        );
        let total = n_rows * hc;
        self.pool.parallel_n(total, |tid, nt| {
            let mut task = tid;
            while task < total {
                let (r, st) = (task / hc, task % hc);
                let hyp_s = unsafe {
                    std::slice::from_raw_parts_mut((hyp_a as *mut f32).add(r * hc_w + st * h), h)
                };
                let ss = if add_addr != 0 {
                    let src = unsafe {
                        std::slice::from_raw_parts((add_addr as *const u16).add(r * h), h)
                    };
                    axpy_sumsq(hyp_s, src, gains[r][st])
                } else {
                    dot_f32(hyp_s, hyp_s)
                };
                let inv = (ss * inv_h + eps).sqrt().recip();
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((in_a as *mut u16).add(r * hc_w + st * h), h)
                };
                norm_to_bf16(hyp_s, &norm_w[st * h..(st + 1) * h], inv, dst);
                unsafe { flush_range(dst.as_ptr().cast::<u8>(), h * 2) };
                task += nt;
            }
        });
        Ok(())
    }

    pub(super) fn run_inject_dots(
        pool: &ThreadPool,
        in_8192_vir: usize,
        n_rows: usize,
        hc: usize,
        hc_w: usize,
        iw: &[u16],
        out: &mut [[f32; 4]; MAX_BATCH],
    ) {
        let (inv_hc, out_a) = (1.0 / hc as f32, out.as_mut_ptr() as usize);
        pool.parallel_n(n_rows * hc, |tid, nt| {
            let mut task = tid;
            while task < n_rows * hc {
                let (r, st) = (task / hc, task % hc);
                let xr = unsafe {
                    std::slice::from_raw_parts((in_8192_vir as *const u16).add(r * hc_w), hc_w)
                };
                let v = 2.0 * sigmoid(inv_hc * dot_bf16(&iw[st * hc_w..(st + 1) * hc_w], xr));
                unsafe { (*(out_a as *mut [f32; 4]).add(r))[st] = v };
                task += nt;
            }
        });
    }

    pub(super) fn capture_mix_tap(
        &self,
        i: usize,
        n_rows: usize,
        tap_base: usize,
        taps: &mut Option<(&mut Vec<f32>, DflashTap)>,
    ) -> Result<(), String> {
        let Some((tv, DflashTap::Mix)) = taps.as_mut() else {
            return Ok(());
        };
        if i == 0 {
            return Ok(());
        }
        let Some(tidx) = DFLASH_TARGETS.iter().position(|&t| t == i - 1) else {
            return Ok(());
        };
        let h = self.cfg.hidden_size;
        self.scratch.hc_y.inval_fast(n_rows * h * 2)?;
        let y =
            unsafe { std::slice::from_raw_parts(self.scratch.hc_y.vir as *const u16, n_rows * h) };
        for r in 0..n_rows {
            let dst = &mut tv[tap_base + r * DFLASH_TAP_WIDTH + tidx * h
                ..tap_base + r * DFLASH_TAP_WIDTH + (tidx + 1) * h];
            bf16_to_f32_slice(&y[r * h..(r + 1) * h], dst);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_batch(
        &mut self,
        gguf: &GgufFile,
        tokens: &[u32],
        batch_cap: usize,
        state: &mut Qwen4State,
        verify_log: &mut VerifyLog,
        mut deferred: Option<(&VerifyLog, usize, usize)>,
        need_logits: bool,
        mut taps_out: Option<(&mut Vec<f32>, DflashTap)>,
        perf: &mut VerifyPerf,
        stop: &AtomicBool,
    ) -> Result<[u32; MAX_BATCH], String> {
        let n_rows = tokens.len();
        self.doorbell.switch_batch(batch_cap)?;
        verify_log.stride = batch_cap;
        let t_total = Instant::now();
        self.doorbell.reset_gap();
        let _ = self.doorbell.take_stats();

        let (h, hc, hc_w, pos_start) = (
            self.cfg.hidden_size,
            self.cfg.hc_count,
            self.cfg.hc_count * self.cfg.hidden_size,
            state.pos,
        );
        let (inv_hc, eps) = (1.0 / hc as f32, self.cfg.eps);
        state.history.truncate(pos_start);
        state.history.extend_from_slice(tokens);
        let tap_base = match taps_out.as_mut() {
            Some((tv, _)) => {
                let b = tv.len();
                tv.resize(b + n_rows * DFLASH_TAP_WIDTH, 0.0);
                b
            }
            None => 0,
        };

        let t_emb = Instant::now();
        let use_npu_qsa = pos_start + n_rows <= QSA_CONTEXT;
        let (qa_fl, qa_nf, qa_cols) = if use_npu_qsa {
            qsa_flags(
                pos_start + n_rows,
                self.doorbell.cmds.qsa_attend.flag_word.expect("qsa flag"),
            )
        } else {
            ([(0usize, 0i32); QSA_FLAGS], 0, 0)
        };
        self.embed_batch(gguf, tokens, batch_cap, pos_start, use_npu_qsa, qa_cols)?;
        perf.embed_cpu_us += t_emb.elapsed().as_secs_f64() * 1e6;

        let (mut inj_a, mut inj_b) = ([[0.0f32; 4]; MAX_BATCH], [[0.0f32; 4]; MAX_BATCH]);
        let (cur_slot, num_layers) = (verify_log.slot_idx, self.cfg.num_layers);
        let (mut next_chained, mut next_tap_only, mut final_chained) = (false, false, false);

        for i in 0..num_layers {
            if stop.load(Ordering::Relaxed) {
                return Err("interrupted".into());
            }
            if self.layers[i].ple.is_some() && self.ple_reader.is_some() {
                self.run_ple_layer(
                    gguf, state, verify_log, i, n_rows, batch_cap, pos_start, &inj_b, perf,
                )?;
            }
            if !self.use_npu_step {
                let t_hc = Instant::now();
                let add = (i > 0 && self.layers[i].ple.is_none()).then_some(&self.scratch.moe_y);
                self.hc_cpu_norm(n_rows, add, &inj_b, &self.layers[i].attn_mix.norm)?;
                if let Some((tv, DflashTap::Plain)) = taps_out.as_mut()
                    && i > 0
                    && let Some(tidx) = DFLASH_TARGETS.iter().position(|&t| t == i - 1)
                {
                    let hyp = unsafe {
                        std::slice::from_raw_parts(
                            self.scratch.hyper_cmm.vir as *const f32,
                            n_rows * hc_w,
                        )
                    };
                    for r in 0..n_rows {
                        let dst = &mut tv[tap_base + r * DFLASH_TAP_WIDTH + tidx * h
                            ..tap_base + r * DFLASH_TAP_WIDTH + (tidx + 1) * h];
                        dst.fill(0.0);
                        for st in 0..hc {
                            let s = &hyp[r * hc_w + st * h..r * hc_w + (st + 1) * h];
                            for d in 0..h {
                                dst[d] += s[d] * inv_hc;
                            }
                        }
                    }
                }
                perf.hc_cpu_us += t_hc.elapsed().as_secs_f64() * 1e6;
            }

            let step_tbl = self.step_layers[i].attn_step.phy;
            match self.cfg.layer_types[i] {
                LayerKind::Linear => {
                    if next_chained && !next_tap_only {
                        next_chained = false;
                    } else if next_tap_only {
                        (next_chained, next_tap_only) = (false, false);
                        self.capture_mix_tap(i, n_rows, tap_base, &mut taps_out)?;
                        let ts = Instant::now();
                        let sr = self.doorbell.cmds.step_router.clone();
                        self.doorbell.exec_many(
                            &[(&sr, self.step_layers[i].mlp_step.phy)],
                            &[],
                            || {},
                        )?;
                        perf.router_npu_us += ts.elapsed().as_secs_f64() * 1e6;
                    } else {
                        self.run_unchained_gdn(
                            gguf,
                            state,
                            &mut deferred,
                            i,
                            cur_slot,
                            n_rows,
                            pos_start,
                            step_tbl,
                            &mut inj_a,
                            &mut taps_out,
                            tap_base,
                            perf,
                        )?;
                    }
                }
                LayerKind::Full => {
                    self.run_qsa_layer(
                        state,
                        &mut deferred,
                        i,
                        n_rows,
                        pos_start,
                        step_tbl,
                        use_npu_qsa,
                        &qa_fl[..qa_nf],
                        &mut next_chained,
                        &mut inj_a,
                        &mut taps_out,
                        tap_base,
                        perf,
                    )?;
                }
            }

            if !self.use_npu_step {
                let th = Instant::now();
                self.hc_cpu_norm(
                    n_rows,
                    Some(&self.scratch.out_2048),
                    &inj_a,
                    &self.layers[i].mlp_mix.norm,
                )?;
                perf.hc_cpu_us += th.elapsed().as_secs_f64() * 1e6;
                let tr = Instant::now();
                let mr = self.doorbell.cmds.mix_router.clone();
                let mt = self.layers[i].mlp_mix.table.phy;
                let (iw, in_a) = (
                    &self.layers[i].mlp_inject,
                    self.scratch.in_8192.vir as usize,
                );
                self.doorbell.exec_many(&[(&mr, mt)], &[], || {
                    Self::run_inject_dots(&self.pool, in_a, n_rows, hc, hc_w, iw, &mut inj_b);
                })?;
                perf.router_npu_us += tr.elapsed().as_secs_f64() * 1e6;
            }

            let (gmask, ngroups, moe_tbl) = self.pack_router_experts(i, n_rows, batch_cap, perf);
            self.run_chain_b(
                state,
                &mut deferred,
                i,
                cur_slot,
                gmask,
                ngroups,
                moe_tbl,
                need_logits,
                &taps_out,
                &mut next_chained,
                &mut next_tap_only,
                &mut final_chained,
                perf,
            )?;
        }

        let mut preds = [0u32; MAX_BATCH];
        if need_logits {
            self.run_lm_head(n_rows, &inj_b, final_chained, &mut preds, perf)?;
        }
        let (nc, gap_us, gap_n) = self.doorbell.take_stats();
        perf.npu_cmds += nc;
        perf.cmd_gap_us += gap_us;
        perf.cmd_gap_samples += gap_n;
        perf.total_us += t_total.elapsed().as_secs_f64() * 1e6;
        perf.rounds += 1;
        perf.total_tokens += n_rows;
        let _ = eps;
        Ok(preds)
    }

    /// Generates tokens with B=32 prefill and B=8 verify.
    pub fn generate(
        &mut self,
        gguf: &GgufFile,
        prompt_ids: &[u32],
        max_tokens: usize,
        eos_ids: &[u32],
        stop: &AtomicBool,
    ) -> Result<GenerateOutput, String> {
        let mut dflash = self.dflash.take();
        let tap_mode = dflash.as_ref().map_or(DflashTap::Mix, |d| d.tap_mode);
        let res = (|| -> Result<_, String> {
            let mut state = Qwen4State::new(&self.cfg);
            self.zero_device_state();
            let mut df_state = DflashState::with_all_chunks(self.dflash_all_lm_chunks);
            for &tid in prompt_ids {
                df_state.note_token(tid);
            }
            let (mut logs, mut cur_l) = (
                [VerifyLog::new(&self.cfg, 0), VerifyLog::new(&self.cfg, 1)],
                0usize,
            );
            let (mut pf_perf, mut dec_perf, mut df_perf) = (
                VerifyPerf::default(),
                VerifyPerf::default(),
                DflashPerf::default(),
            );
            let (t_pf, mut pf_taps, mut anchor, mut pending, mut off) = (
                Instant::now(),
                Vec::with_capacity(if dflash.is_some() {
                    prompt_ids.len() * DFLASH_TAP_WIDTH
                } else {
                    0
                }),
                0u32,
                None::<usize>,
                0usize,
            );
            while off < prompt_ids.len() {
                let rem = prompt_ids.len() - off;
                let cap = if rem >= 16 { B32_BATCH } else { B8_BATCH };
                let clen = rem.min(cap);
                let is_last = off + clen == prompt_ids.len();
                let (cur_log, def) = Self::split_logs(&mut logs, cur_l, pending.take());
                let taps = dflash.is_some().then_some((&mut pf_taps, tap_mode));
                let preds = self.forward_batch(
                    gguf,
                    &prompt_ids[off..off + clen],
                    cap,
                    &mut state,
                    cur_log,
                    def,
                    is_last,
                    taps,
                    &mut pf_perf,
                    stop,
                )?;
                Self::commit_meta(&self.cfg, &mut state, &logs[cur_l], off, clen);
                pending = Some(clen);
                cur_l ^= 1;
                if is_last {
                    anchor = preds[clen - 1];
                }
                off += clen;
            }
            self.doorbell.switch_batch(B8_BATCH)?;
            if let Some(ref mut df) = dflash {
                df.inject_context(
                    &mut self.doorbell,
                    &self.pool,
                    &mut df_state,
                    &pf_taps,
                    0,
                    &mut df_perf,
                )?;
            }
            let prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;

            let t_dec = Instant::now();
            let mut emitted = Vec::with_capacity(max_tokens);
            let mut hit_eos = eos_ids.contains(&anchor);
            if !hit_eos && max_tokens > 0 {
                df_state.note_token(anchor);
                emitted.push(anchor);
            }
            let mut rtaps = Vec::with_capacity(B8_BATCH * DFLASH_TAP_WIDTH);
            while !hit_eos && emitted.len() < max_tokens && !stop.load(Ordering::Relaxed) {
                let spos = state.pos;
                if let Some(ref mut df) = dflash {
                    let draft = df.draft_block(
                        &mut self.doorbell,
                        &self.pool,
                        gguf,
                        &mut df_state,
                        anchor,
                        spos,
                        &mut df_perf,
                    )?;
                    let mut blk = [0u32; B8_BATCH];
                    blk[0] = anchor;
                    blk[1..].copy_from_slice(&draft);
                    rtaps.clear();
                    let (cur_log, def) = Self::split_logs(&mut logs, cur_l, pending.take());
                    let preds = self.forward_batch(
                        gguf,
                        &blk,
                        B8_BATCH,
                        &mut state,
                        cur_log,
                        def,
                        true,
                        Some((&mut rtaps, tap_mode)),
                        &mut dec_perf,
                        stop,
                    )?;
                    let ta = Instant::now();
                    let mut matched = 0usize;
                    while matched < DFLASH_DRAFT_LEN && preds[matched] == draft[matched] {
                        matched += 1;
                    }
                    let (next_a, n_acc) = (preds[matched], matched + 1);
                    dec_perf.accept_cpu_us += ta.elapsed().as_secs_f64() * 1e6;
                    for &t in draft[..matched].iter().chain(std::iter::once(&next_a)) {
                        if emitted.len() >= max_tokens || eos_ids.contains(&t) {
                            hit_eos = eos_ids.contains(&t);
                            break;
                        }
                        df_state.note_token(t);
                        emitted.push(t);
                    }
                    df_perf.rounds += 1;
                    df_perf.total_matched += matched;
                    df_perf.total_emitted += n_acc;
                    df_perf.accept_hist[matched] += 1;
                    Self::commit_meta(&self.cfg, &mut state, &logs[cur_l], spos, n_acc);
                    pending = Some(n_acc);
                    cur_l ^= 1;
                    df.inject_context(
                        &mut self.doorbell,
                        &self.pool,
                        &mut df_state,
                        &rtaps[..n_acc * DFLASH_TAP_WIDTH],
                        spos,
                        &mut df_perf,
                    )?;
                    anchor = next_a;
                } else {
                    let (cur_log, def) = Self::split_logs(&mut logs, cur_l, pending.take());
                    let preds = self.forward_batch(
                        gguf,
                        &[anchor],
                        B8_BATCH,
                        &mut state,
                        cur_log,
                        def,
                        true,
                        None,
                        &mut dec_perf,
                        stop,
                    )?;
                    let next_a = preds[0];
                    if eos_ids.contains(&next_a) {
                        hit_eos = true;
                    } else {
                        emitted.push(next_a);
                    }
                    Self::commit_meta(&self.cfg, &mut state, &logs[cur_l], spos, 1);
                    pending = Some(1);
                    cur_l ^= 1;
                    anchor = next_a;
                }
            }
            Ok((
                emitted,
                pf_perf,
                dec_perf,
                df_perf,
                prefill_ms,
                t_dec.elapsed().as_secs_f64() * 1e3,
            ))
        })();
        self.dflash = dflash;
        res
    }

    fn split_logs(
        logs: &mut [VerifyLog; 2],
        cur_l: usize,
        pending: Option<usize>,
    ) -> (&mut VerifyLog, Option<(&VerifyLog, usize, usize)>) {
        let (a, b) = logs.split_at_mut(1);
        match (cur_l, pending) {
            (0, Some(n)) => (&mut a[0], Some((&b[0], n, 0))),
            (0, None) => (&mut a[0], None),
            (_, Some(n)) => (&mut b[0], Some((&a[0], n, 0))),
            (_, None) => (&mut b[0], None),
        }
    }
}
