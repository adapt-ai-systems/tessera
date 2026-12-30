//! Pure-OSS 5-layer DFlash2 speculative drafter over resident NVFP4.

#[cfg(feature = "ax8860")]
use super::doorbell::{CmmBuf, write_table};
use super::doorbell::{LM_CHUNK_ROWS, LM_CHUNKS};
#[cfg(feature = "ax8860")]
use super::gguf::GgufFile;
#[cfg(feature = "ax8860")]
use super::math::{
    conv_finish_row, conv_prep_row, dot_f32, flush_range, inval_range, norm_f32_bf16,
};
#[cfg(feature = "ax8860")]
use super::pool::ThreadPool;
#[cfg(feature = "ax8860")]
use super::weights::ResProduct;
#[cfg(feature = "ax8860")]
use std::path::Path;
#[cfg(feature = "ax8860")]
use tessera_gpukit::ax8860::Context;

pub(crate) const DFLASH_LAYERS: usize = 5;
pub(crate) const DFLASH_HIDDEN: usize = 2048;
pub(crate) const DFLASH_FFN: usize = 6144;
pub(crate) const DFLASH_KV_HEADS: usize = 2;
pub(crate) const DFLASH_HEAD_DIM: usize = 128;
pub(crate) const DFLASH_ROPE_DIM: usize = 128;
pub(crate) const DFLASH_BLOCK: usize = 8;
pub(crate) const DFLASH_DRAFT_LEN: usize = 7;
pub(crate) const DFLASH_SEL_RANK: usize = 256;
pub(crate) const DFLASH_TOP_K: usize = 16;
pub(crate) const DFLASH_WINDOW: usize = 2048;
pub(crate) const DFLASH_MASK_ID: u32 = 248_077;
pub(crate) const DFLASH_TARGETS: [usize; 5] = [19, 23, 27, 31, 35];
pub(crate) const DFLASH_TAP_WIDTH: usize = DFLASH_TARGETS.len() * DFLASH_HIDDEN;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DflashTap {
    Plain,
    Mix,
}

#[derive(Default, Clone, Debug)]
pub struct DflashPerf {
    pub rounds: usize,
    pub total_matched: usize,
    pub total_emitted: usize,
    pub accept_hist: [usize; 8],
    pub ctx_inject_us: f64,
    pub layers_npu_us: f64,
    pub layers_cpu_us: f64,
    pub lm_head_us: f64,
    pub selector_us: f64,
    pub total_draft_us: f64,
}

impl DflashPerf {
    pub fn print_report(&self, label: &str) {
        if self.rounds == 0 {
            return;
        }
        let r = self.rounds as f64;
        let tot_ms = self.total_draft_us / r / 1e3;
        let inj_ms = self.ctx_inject_us / r / 1e3;
        let full_ms = tot_ms + inj_ms;
        println!("\n=== DFlash2 Report ({label}, {} rounds) ===", self.rounds);
        println!(
            "Acceptance: {:.2}/8.00 (draft {:.2}/7.00, {:.1}%) hist={:?}",
            self.total_emitted as f64 / r,
            self.total_matched as f64 / r,
            100.0 * (self.total_matched as f64 / r) / 7.0,
            self.accept_hist
        );
        println!(
            "Wall: {:.3} ms/round (draft={:.3} + inject={:.3})",
            full_ms, tot_ms, inj_ms
        );
        for (name, ms) in [
            ("ctx_inject", inj_ms),
            ("layers_npu", self.layers_npu_us / r / 1e3),
            ("layers_cpu", self.layers_cpu_us / r / 1e3),
            ("lm_head_b8", self.lm_head_us / r / 1e3),
            ("selector", self.selector_us / r / 1e3),
        ] {
            println!(
                "  {name:<18} {ms:7.3} ms ({:5.1}%)",
                100.0 * ms / full_ms.max(1e-9)
            );
        }
    }
}

pub(crate) struct DflashState {
    pub k_cache: [[Vec<u16>; DFLASH_KV_HEADS]; DFLASH_LAYERS],
    pub v_cache: [[Vec<u16>; DFLASH_KV_HEADS]; DFLASH_LAYERS],
    pub ctx_len: usize,
    pub active_chunks: [bool; LM_CHUNKS],
    pub(super) scratch_x: Vec<f32>,
    pub(super) scratch_h: Vec<f32>,
}

impl Default for DflashState {
    fn default() -> Self {
        Self::new()
    }
}

impl DflashState {
    pub(crate) fn new() -> Self {
        Self::with_all_chunks(false)
    }

    pub(crate) fn with_all_chunks(all: bool) -> Self {
        let init_n = if all { LM_CHUNKS } else { 4.min(LM_CHUNKS) };
        let mut active_chunks = [false; LM_CHUNKS];
        active_chunks[..init_n].fill(true);
        Self {
            k_cache: std::array::from_fn(|_| {
                std::array::from_fn(|_| Vec::with_capacity(512 * DFLASH_HEAD_DIM))
            }),
            v_cache: std::array::from_fn(|_| {
                std::array::from_fn(|_| Vec::with_capacity(512 * DFLASH_HEAD_DIM))
            }),
            ctx_len: 0,
            active_chunks,
            scratch_x: vec![0.0; DFLASH_BLOCK * DFLASH_HIDDEN],
            scratch_h: vec![0.0; DFLASH_BLOCK * DFLASH_HIDDEN],
        }
    }

    #[inline]
    pub(crate) fn note_token(&mut self, tid: u32) {
        let c = (tid as usize) / LM_CHUNK_ROWS;
        if c < LM_CHUNKS {
            self.active_chunks[c] = true;
        }
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        let elems = len * DFLASH_HEAD_DIM;
        for l in 0..DFLASH_LAYERS {
            for kh in 0..DFLASH_KV_HEADS {
                self.k_cache[l][kh].truncate(elems);
                self.v_cache[l][kh].truncate(elems);
            }
        }
        self.ctx_len = len;
    }
}

#[cfg(feature = "ax8860")]
pub(super) struct DflashLayer {
    pub(super) attn_norm: Vec<f32>,
    pub(super) attn_conv_base: Vec<f32>,
    pub(super) attn_conv_proj: ResProduct,
    pub(super) kv_ctx: ResProduct,
    pub(super) qkv: ResProduct,
    pub(super) q_norm: Vec<f32>,
    pub(super) k_norm: Vec<f32>,
    pub(super) attn_out: ResProduct,
    pub(super) ffn_norm: Vec<f32>,
    pub(super) ffn_conv_base: Vec<f32>,
    pub(super) ffn_conv_proj: ResProduct,
    _ffn_gu: ResProduct,
    _ffn_down: ResProduct,
    pub(super) ffn_block: CmmBuf,
}

#[cfg(feature = "ax8860")]
pub(super) struct DflashScratch {
    pub(super) in_10240: CmmBuf,
    pub(super) in_2048: CmmBuf,
    pub(super) out_512: [CmmBuf; 2],
    pub(super) out_2048: CmmBuf,
    pub(super) out_2560: CmmBuf,
    ffn_parts: CmmBuf,
    pub(super) lm_out: [CmmBuf; 2],
}

#[cfg(feature = "ax8860")]
impl DflashScratch {
    fn new(ctx: &Context) -> Result<Self, String> {
        let inv = |sz: usize| -> Result<CmmBuf, String> {
            let b = CmmBuf::alloc_cached(ctx, sz)?;
            b.invalidate()?;
            Ok(b)
        };
        Ok(Self {
            in_10240: CmmBuf::alloc_cached(ctx, DFLASH_BLOCK * DFLASH_TAP_WIDTH * 2)?,
            in_2048: CmmBuf::alloc_cached(ctx, DFLASH_BLOCK * DFLASH_HIDDEN * 2)?,
            out_512: [inv(DFLASH_BLOCK * 512 * 2)?, inv(DFLASH_BLOCK * 512 * 2)?],
            out_2048: inv(DFLASH_BLOCK * DFLASH_HIDDEN * 2)?,
            out_2560: inv(DFLASH_BLOCK * 2560 * 2)?,
            ffn_parts: CmmBuf::alloc_cached(ctx, 4 * DFLASH_BLOCK * DFLASH_HIDDEN * 4)?,
            lm_out: [
                inv(DFLASH_BLOCK * LM_CHUNK_ROWS * 2)?,
                inv(DFLASH_BLOCK * LM_CHUNK_ROWS * 2)?,
            ],
        })
    }
}

#[cfg(feature = "ax8860")]
pub(crate) struct DflashDrafter {
    pub(super) gguf: GgufFile,
    pub(super) scratch: DflashScratch,
    pub(super) fc: ResProduct,
    pub(super) enc_norm: Vec<f32>,
    pub(super) layers: Vec<DflashLayer>,
    pub(super) output_norm: Vec<f32>,
    pub(super) selector_hidden: ResProduct,
    pub(super) lm_tables: Vec<[CmmBuf; 2]>,
    rope_inv: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    pub(super) eps: f32,
    pub mask_id: u32,
    pub vocab_size: usize,
    pub tap_mode: DflashTap,
}

#[cfg(feature = "ax8860")]
impl DflashDrafter {
    pub(crate) fn load(
        ctx: &Context,
        gguf_path: &Path,
        lm_chunks: &[(u64, u64, u64)],
        vocab_size: usize,
        tap_mode: DflashTap,
        threads: usize,
    ) -> Result<Self, String> {
        let gguf = GgufFile::open(gguf_path, false)?;
        let eps = gguf.kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6);
        let theta = gguf.kv_f32("dflash.rope.freq_base", 10_000_000.0);
        let half_rot = DFLASH_ROPE_DIM / 2;
        let rope_inv: Vec<f32> = (0..half_rot)
            .map(|j| 1.0f32 / theta.powf((2 * j) as f32 / (DFLASH_ROPE_DIM as f32)))
            .collect();

        #[cfg(target_os = "linux")]
        for name in ["selector_predecessor.weight", "selector_successor.weight"] {
            if let Ok(sl) = gguf.tensor_bf16(name) {
                unsafe {
                    let _ = libc::madvise(
                        sl.as_ptr() as *mut libc::c_void,
                        sl.len() * 2,
                        libc::MADV_WILLNEED,
                    );
                }
                let (mut sum, mut i) = (0u64, 0usize);
                while i < sl.len() {
                    sum = sum.wrapping_add(u64::from(sl[i]));
                    i += 2048;
                }
                std::hint::black_box(sum);
            }
        }

        let sc = DflashScratch::new(ctx)?;
        let fc = ResProduct::from_parts(
            ctx,
            &[(gguf.tensor_bf16("fc.weight")?, DFLASH_HIDDEN)],
            DFLASH_TAP_WIDTH,
            DFLASH_HIDDEN,
            sc.in_10240.phy,
            sc.out_2048.phy,
            threads,
        )?;
        let enc_norm = gguf.tensor_f32("enc.output_norm.weight")?;

        let mut layers = Vec::with_capacity(DFLASH_LAYERS);
        for l in 0..DFLASH_LAYERS {
            let attn_conv_proj = ResProduct::from_parts(
                ctx,
                &[(
                    gguf.tensor_bf16(&format!("blk.{l}.attn_conv_proj.weight"))?,
                    512,
                )],
                DFLASH_HIDDEN,
                512,
                sc.in_2048.phy,
                sc.out_512[0].phy,
                threads,
            )?;
            let q = gguf.tensor_bf16(&format!("blk.{l}.attn_q.weight"))?;
            let k = gguf.tensor_bf16(&format!("blk.{l}.attn_k.weight"))?;
            let v = gguf.tensor_bf16(&format!("blk.{l}.attn_v.weight"))?;
            let kv_ctx = ResProduct::from_parts(
                ctx,
                &[(k, 256), (v, 256)],
                DFLASH_HIDDEN,
                512,
                sc.in_2048.phy,
                sc.out_512[l & 1].phy,
                threads,
            )?;
            let qkv = ResProduct::from_parts(
                ctx,
                &[(q, 2048), (k, 256), (v, 256)],
                DFLASH_HIDDEN,
                2560,
                sc.in_2048.phy,
                sc.out_2560.phy,
                threads,
            )?;
            let attn_out = ResProduct::from_parts(
                ctx,
                &[(
                    gguf.tensor_bf16(&format!("blk.{l}.attn_output.weight"))?,
                    DFLASH_HIDDEN,
                )],
                DFLASH_HIDDEN,
                DFLASH_HIDDEN,
                sc.in_2048.phy,
                sc.out_2048.phy,
                threads,
            )?;
            let ffn_conv_proj = ResProduct::from_parts(
                ctx,
                &[(
                    gguf.tensor_bf16(&format!("blk.{l}.ffn_conv_proj.weight"))?,
                    512,
                )],
                DFLASH_HIDDEN,
                512,
                sc.in_2048.phy,
                sc.out_512[0].phy,
                threads,
            )?;
            let ffn_gu = ResProduct::from_parts(
                ctx,
                &[
                    (
                        gguf.tensor_bf16(&format!("blk.{l}.ffn_gate.weight"))?,
                        DFLASH_FFN,
                    ),
                    (
                        gguf.tensor_bf16(&format!("blk.{l}.ffn_up.weight"))?,
                        DFLASH_FFN,
                    ),
                ],
                DFLASH_HIDDEN,
                2 * DFLASH_FFN,
                sc.in_2048.phy,
                sc.out_2048.phy,
                threads,
            )?;
            let ffn_down = ResProduct::from_parts(
                ctx,
                &[(
                    gguf.tensor_bf16(&format!("blk.{l}.ffn_down.weight"))?,
                    DFLASH_HIDDEN,
                )],
                DFLASH_FFN,
                DFLASH_HIDDEN,
                sc.in_2048.phy,
                sc.out_2048.phy,
                threads,
            )?;
            let mut ffn_block = CmmBuf::alloc_cached(ctx, 128)?;
            write_table(
                &mut ffn_block,
                &[
                    sc.in_2048.phy,
                    ffn_gu.w.phy,
                    ffn_gu.scales.phy,
                    ffn_gu.factors.phy,
                    ffn_down.w.phy,
                    ffn_down.scales.phy,
                    ffn_down.factors.phy,
                    sc.out_2048.phy,
                    sc.ffn_parts.phy,
                ],
            )?;
            layers.push(DflashLayer {
                attn_norm: gguf.tensor_f32(&format!("blk.{l}.attn_norm.weight"))?,
                attn_conv_base: gguf.tensor_f32(&format!("blk.{l}.attn_conv_base"))?,
                attn_conv_proj,
                kv_ctx,
                qkv,
                q_norm: gguf.tensor_f32(&format!("blk.{l}.attn_q_norm.weight"))?,
                k_norm: gguf.tensor_f32(&format!("blk.{l}.attn_k_norm.weight"))?,
                attn_out,
                ffn_norm: gguf.tensor_f32(&format!("blk.{l}.ffn_norm.weight"))?,
                ffn_conv_base: gguf.tensor_f32(&format!("blk.{l}.ffn_conv_base"))?,
                ffn_conv_proj,
                _ffn_gu: ffn_gu,
                _ffn_down: ffn_down,
                ffn_block,
            });
        }

        let output_norm = gguf.tensor_f32("output_norm.weight")?;
        let selector_hidden = ResProduct::from_parts(
            ctx,
            &[(gguf.tensor_bf16("selector_hidden.weight")?, DFLASH_SEL_RANK)],
            DFLASH_HIDDEN,
            512,
            sc.in_2048.phy,
            sc.out_512[0].phy,
            threads,
        )?;
        let mut lm_tables = Vec::with_capacity(LM_CHUNKS);
        for &(wp, sp, fp) in lm_chunks {
            let mut t0 = CmmBuf::alloc_cached(ctx, 64)?;
            write_table(&mut t0, &[sc.in_2048.phy, wp, sp, fp, sc.lm_out[0].phy, 0])?;
            let mut t1 = CmmBuf::alloc_cached(ctx, 64)?;
            write_table(&mut t1, &[sc.in_2048.phy, wp, sp, fp, sc.lm_out[1].phy, 0])?;
            lm_tables.push([t0, t1]);
        }

        let (mut rope_cos, mut rope_sin) = (vec![0.0f32; 8192 * 64], vec![0.0f32; 8192 * 64]);
        for pos in 0..8192usize {
            for j in 0..64usize {
                let ang = ((pos as f64 * f64::from(rope_inv[j])) % std::f64::consts::TAU) as f32;
                let (s, c) = ang.sin_cos();
                rope_cos[pos * 64 + j] = c;
                rope_sin[pos * 64 + j] = s;
            }
        }
        Ok(Self {
            gguf,
            scratch: sc,
            fc,
            enc_norm,
            layers,
            output_norm,
            selector_hidden,
            lm_tables,
            rope_inv,
            rope_cos,
            rope_sin,
            eps,
            mask_id: DFLASH_MASK_ID,
            vocab_size,
            tap_mode,
        })
    }

    #[inline]
    pub(super) fn rope_at(&self, pos: usize, cos_o: &mut [f32; 64], sin_o: &mut [f32; 64]) {
        if pos < 8192 {
            cos_o.copy_from_slice(&self.rope_cos[pos * 64..(pos + 1) * 64]);
            sin_o.copy_from_slice(&self.rope_sin[pos * 64..(pos + 1) * 64]);
        } else {
            for j in 0..64 {
                let ang =
                    ((pos as f64 * f64::from(self.rope_inv[j])) % std::f64::consts::TAU) as f32;
                (sin_o[j], cos_o[j]) = ang.sin_cos();
            }
        }
    }

    pub(super) fn rms_pack(
        pool: &ThreadPool,
        x: &[f32],
        w: &[f32],
        eps: f32,
        h_norm: &mut [f32],
        dst: &mut CmmBuf,
    ) {
        let (h_addr, b_addr, inv_n) = (
            h_norm.as_mut_ptr() as usize,
            dst.vir as usize,
            1.0 / (DFLASH_HIDDEN as f32),
        );
        pool.parallel_n(DFLASH_BLOCK, |tid, nt| {
            let mut b = tid;
            while b < DFLASH_BLOCK {
                let off = b * DFLASH_HIDDEN;
                let xb = &x[off..off + DFLASH_HIDDEN];
                let inv = (dot_f32(xb, xb) * inv_n + eps).sqrt().recip();
                let hb = unsafe {
                    std::slice::from_raw_parts_mut((h_addr as *mut f32).add(off), DFLASH_HIDDEN)
                };
                let bb = unsafe {
                    std::slice::from_raw_parts_mut((b_addr as *mut u16).add(off), DFLASH_HIDDEN)
                };
                norm_f32_bf16(xb, w, inv, hb, bb);
                unsafe { flush_range(bb.as_ptr().cast::<u8>(), DFLASH_HIDDEN * 2) };
                b += nt;
            }
        });
    }

    pub(super) fn conv_prep(
        pool: &ThreadPool,
        h_norm: &[f32],
        base: &[f32],
        coeff: &CmmBuf,
        dst: &mut CmmBuf,
    ) {
        let (b0, b1) = (
            &base[0..DFLASH_HIDDEN],
            &base[DFLASH_HIDDEN..2 * DFLASH_HIDDEN],
        );
        let (c_addr, bf_addr) = (coeff.vir as usize, dst.vir as usize);
        pool.parallel_n(DFLASH_BLOCK, |tid, nt| {
            let mut b = tid;
            while b < DFLASH_BLOCK {
                let xb = &h_norm[b * DFLASH_HIDDEN..(b + 1) * DFLASH_HIDDEN];
                let xp = (b > 0).then(|| &h_norm[(b - 1) * DFLASH_HIDDEN..b * DFLASH_HIDDEN]);
                let cb = unsafe {
                    let p = (c_addr as *const u16).add(b * 512);
                    inval_range(p.cast::<u8>(), 512 * 2);
                    std::slice::from_raw_parts(p, 512)
                };
                let bb = unsafe {
                    std::slice::from_raw_parts_mut(
                        (bf_addr as *mut u16).add(b * DFLASH_HIDDEN),
                        DFLASH_HIDDEN,
                    )
                };
                conv_prep_row(xb, xp, b0, b1, cb, bb);
                unsafe { flush_range(bb.as_ptr().cast::<u8>(), DFLASH_HIDDEN * 2) };
                b += nt;
            }
        });
    }

    pub(super) fn conv_finish(
        pool: &ThreadPool,
        raw_o_cmm: &CmmBuf,
        base: &[f32],
        coeff: &[u16],
        x: &mut [f32],
        next_norm: Option<(&[f32], f32, &mut [f32], &mut CmmBuf)>,
    ) {
        let (b0, b1) = (
            &base[2 * DFLASH_HIDDEN..3 * DFLASH_HIDDEN],
            &base[3 * DFLASH_HIDDEN..4 * DFLASH_HIDDEN],
        );
        let o_addr = raw_o_cmm.vir as usize;
        pool.parallel_n(DFLASH_BLOCK, |tid, nt| {
            let mut b = tid;
            while b < DFLASH_BLOCK {
                unsafe {
                    inval_range(
                        (o_addr as *const u8).add(b * DFLASH_HIDDEN * 2),
                        DFLASH_HIDDEN * 2,
                    )
                };
                b += nt;
            }
        });
        let raw_o = unsafe {
            std::slice::from_raw_parts(o_addr as *const u16, DFLASH_BLOCK * DFLASH_HIDDEN)
        };
        let (x_addr, inv_n) = (x.as_mut_ptr() as usize, 1.0 / (DFLASH_HIDDEN as f32));
        let next_cfg =
            next_norm.map(|(w, eps, h, d)| (w, eps, h.as_mut_ptr() as usize, d.vir as usize));
        pool.parallel_n(DFLASH_BLOCK, |tid, nt| {
            let mut b = tid;
            while b < DFLASH_BLOCK {
                let off = b * DFLASH_HIDDEN;
                let ob = &raw_o[off..off + DFLASH_HIDDEN];
                let op = (b > 0).then(|| &raw_o[(b - 1) * DFLASH_HIDDEN..off]);
                let xb = unsafe {
                    std::slice::from_raw_parts_mut((x_addr as *mut f32).add(off), DFLASH_HIDDEN)
                };
                let ss = conv_finish_row(ob, op, b0, b1, &coeff[b * 512..(b + 1) * 512], xb);
                if let Some((w, eps, ha, ba)) = next_cfg {
                    let inv = (ss * inv_n + eps).sqrt().recip();
                    let hb = unsafe {
                        std::slice::from_raw_parts_mut((ha as *mut f32).add(off), DFLASH_HIDDEN)
                    };
                    let bb = unsafe {
                        std::slice::from_raw_parts_mut((ba as *mut u16).add(off), DFLASH_HIDDEN)
                    };
                    norm_f32_bf16(xb, w, inv, hb, bb);
                    unsafe { flush_range(bb.as_ptr().cast::<u8>(), DFLASH_HIDDEN * 2) };
                }
                b += nt;
            }
        });
    }
}
