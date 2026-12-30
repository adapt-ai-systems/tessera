//! Qwen4 config, recurrent state, and CMM weight loaders.

use super::gguf::{GgufFile, GgufVal};

#[cfg(feature = "ax8860")]
use super::doorbell::{
    CmmBuf, GDN_OUT_ROWS, LM_CHUNK_ROWS, LM_CHUNKS, MAX_BATCH, QSA_CONTEXT, QSA_OUT_ROWS,
    ROUTER_ROUTES, write_table,
};
#[cfg(feature = "ax8860")]
use super::gguf::{f32_to_bf16, max_abs_bf16, pack_bf16_nvfp4, pack_f32_nvfp4, unpack_nvfp4};
#[cfg(feature = "ax8860")]
use tessera_gpukit::ax8860::Context;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LayerKind {
    Linear,
    Full,
}

#[derive(Clone, Debug)]
pub struct Qwen4Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub eps: f32,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub lin_key_heads: usize,
    pub lin_val_heads: usize,
    pub lin_key_dim: usize,
    pub lin_val_dim: usize,
    pub lin_conv_k: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub moe_ffn: usize,
    pub shared_ffn: usize,
    pub ple_layer_idx: Option<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_k: usize,
    pub ple_dilation: usize,
    pub idx_heads: usize,
    pub idx_head_dim: usize,
    pub idx_budget: usize,
    pub idx_compress: usize,
    pub(crate) layer_types: Vec<LayerKind>,
}

impl Qwen4Config {
    pub(crate) fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let block_count = gguf.kv_u64("qwen4exp.block_count", 41) as usize;
        let nextn = gguf.kv_u64("qwen4exp.nextn_predict_layers", 1) as usize;
        let num_layers = block_count.saturating_sub(nextn);
        let mut layer_types = Vec::with_capacity(num_layers);
        match gguf.kv.get("qwen4exp.attention.recurrent_layers") {
            Some(GgufVal::U32Arr(a)) => {
                for &v in a.iter().take(num_layers) {
                    layer_types.push(if v != 0 {
                        LayerKind::Linear
                    } else {
                        LayerKind::Full
                    });
                }
            }
            Some(GgufVal::I32Arr(a)) => {
                for &v in a.iter().take(num_layers) {
                    layer_types.push(if v != 0 {
                        LayerKind::Linear
                    } else {
                        LayerKind::Full
                    });
                }
            }
            _ => {
                let iv = gguf.kv_u64("qwen4exp.full_attention_interval", 4) as usize;
                for i in 0..num_layers {
                    layer_types.push(if (i + 1) % iv == 0 {
                        LayerKind::Full
                    } else {
                        LayerKind::Linear
                    });
                }
            }
        }
        let ple_layer_idx = gguf
            .kv_i64_arr("qwen4exp.ple.layers")
            .ok()
            .and_then(|v| v.first().copied())
            .map(|id| id as usize);
        let vocab_size = gguf.tensor("token_embd.weight")?.dims[1] as usize;
        let tsr = gguf.kv_u64("qwen4exp.ssm.time_step_rank", 32) as usize;
        Ok(Self {
            vocab_size,
            hidden_size: gguf.kv_u64("qwen4exp.embedding_length", 2048) as usize,
            num_layers,
            hc_count: gguf.kv_u64("qwen4exp.hyper_connection.count", 4) as usize,
            hc_lowrank: gguf.kv_u64("qwen4exp.hyper_connection.low_rank", 256) as usize,
            eps: gguf.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6),
            num_heads: gguf.kv_u64("qwen4exp.attention.head_count", 16) as usize,
            num_kv_heads: gguf.kv_u64("qwen4exp.attention.head_count_kv", 2) as usize,
            head_dim: gguf.kv_u64("qwen4exp.attention.key_length", 256) as usize,
            rotary_dim: gguf.kv_u64("qwen4exp.rope.dimension_count", 64) as usize,
            rope_theta: gguf.kv_f32("qwen4exp.rope.freq_base", 10_000_000.0),
            lin_key_heads: gguf.kv_u64("qwen4exp.ssm.group_count", 16) as usize,
            lin_val_heads: tsr,
            lin_key_dim: gguf.kv_u64("qwen4exp.ssm.state_size", 128) as usize,
            lin_val_dim: gguf.kv_u64("qwen4exp.ssm.inner_size", 4096) as usize / tsr,
            lin_conv_k: gguf.kv_u64("qwen4exp.ssm.conv_kernel", 4) as usize,
            num_experts: gguf.kv_u64("qwen4exp.expert_count", 256) as usize,
            top_k: gguf.kv_u64("qwen4exp.expert_used_count", 8) as usize,
            moe_ffn: gguf.kv_u64("qwen4exp.expert_feed_forward_length", 512) as usize,
            shared_ffn: gguf.kv_u64("qwen4exp.expert_shared_feed_forward_length", 512) as usize,
            ple_layer_idx,
            ple_embed_dim: 2048,
            ple_conv_k: gguf.kv_u64("qwen4exp.ple.conv_kernel", 4) as usize,
            ple_dilation: gguf.kv_u64("qwen4exp.ple.ngram_size", 3) as usize,
            idx_heads: gguf.kv_u64("qwen4exp.attention.indexer.head_count", 4) as usize,
            idx_head_dim: gguf.kv_u64("qwen4exp.attention.indexer.key_length", 128) as usize,
            idx_budget: gguf.kv_u64("qwen4exp.attention.indexer.top_k", 2048) as usize,
            idx_compress: 4,
            layer_types,
        })
    }
}

#[cfg(feature = "ax8860")]
pub(crate) struct HugeSlab {
    #[cfg(target_os = "linux")]
    raw_ptr: *mut u8,
    raw_len: usize,
    aligned_ptr: *mut u16,
}

#[cfg(feature = "ax8860")]
unsafe impl Send for HugeSlab {}
#[cfg(feature = "ax8860")]
unsafe impl Sync for HugeSlab {}

#[cfg(feature = "ax8860")]
impl HugeSlab {
    pub(crate) fn new_zeroed(elems: usize) -> Self {
        #[cfg(target_os = "linux")]
        unsafe {
            let bytes = (elems * 2).max(4096);
            let align = 2 * 1024 * 1024usize;
            let aligned_len = bytes.next_multiple_of(align);
            let raw_len = aligned_len + align;
            let raw = libc::mmap(
                std::ptr::null_mut(),
                raw_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert!(raw != libc::MAP_FAILED, "HugeSlab mmap({raw_len}) failed");
            let aligned = (raw as usize).next_multiple_of(align) as *mut u8;
            let _ = libc::madvise(aligned.cast(), aligned_len, libc::MADV_HUGEPAGE);
            std::ptr::write_bytes(aligned, 0, bytes);
            Self {
                raw_ptr: raw.cast::<u8>(),
                raw_len,
                aligned_ptr: aligned.cast::<u16>(),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let mut v = vec![0u16; elems.max(1)];
            let (ptr, cap) = (v.as_mut_ptr(), v.capacity());
            std::mem::forget(v);
            Self {
                raw_len: cap,
                aligned_ptr: ptr,
            }
        }
    }

    #[inline]
    pub(crate) fn ptr_at(&self, off: usize) -> *mut u16 {
        unsafe { self.aligned_ptr.add(off) }
    }
}

#[cfg(feature = "ax8860")]
impl Drop for HugeSlab {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            libc::munmap(self.raw_ptr.cast(), self.raw_len);
        }
        #[cfg(not(target_os = "linux"))]
        unsafe {
            let _ = Vec::from_raw_parts(self.aligned_ptr, 0, self.raw_len);
        }
    }
}

#[cfg(feature = "ax8860")]
pub(crate) struct GdnState {
    pub ssm_ptr: *mut u16,
}

#[cfg(feature = "ax8860")]
unsafe impl Send for GdnState {}
#[cfg(feature = "ax8860")]
unsafe impl Sync for GdnState {}

#[cfg(feature = "ax8860")]
pub(crate) struct FullKvState {
    pub k_f16: [Vec<u16>; 2],
    pub v_f16: [Vec<u16>; 2],
    pub idx_k: Vec<f32>,
    pub blk_k: Vec<f32>,
}

#[cfg(feature = "ax8860")]
pub(crate) enum LayerState {
    Linear(GdnState),
    Full(FullKvState),
}

#[cfg(feature = "ax8860")]
pub(crate) struct Qwen4State {
    pub ple_hist: Vec<f32>,
    pub layers: Vec<LayerState>,
    _ssm_slab: HugeSlab,
    pub history: Vec<u32>,
    pub pos: usize,
}

#[cfg(feature = "ax8860")]
impl Qwen4State {
    pub(crate) fn new(cfg: &Qwen4Config) -> Self {
        let hc_w = cfg.hc_count * cfg.hidden_size;
        let ple_hist = (cfg.ple_conv_k - 1) * cfg.ple_dilation;
        let ssm_per = cfg.lin_val_heads * cfg.lin_val_dim * cfg.lin_key_dim;
        let n_lin = cfg
            .layer_types
            .iter()
            .filter(|&&k| k == LayerKind::Linear)
            .count();
        let slab = HugeSlab::new_zeroed(n_lin * ssm_per);
        let mut lin_i = 0usize;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for &kind in &cfg.layer_types {
            match kind {
                LayerKind::Linear => {
                    let ssm_ptr = slab.ptr_at(lin_i * ssm_per);
                    lin_i += 1;
                    layers.push(LayerState::Linear(GdnState { ssm_ptr }));
                }
                LayerKind::Full => layers.push(LayerState::Full(FullKvState {
                    k_f16: [
                        Vec::with_capacity(256 * cfg.head_dim),
                        Vec::with_capacity(256 * cfg.head_dim),
                    ],
                    v_f16: [
                        Vec::with_capacity(256 * cfg.head_dim),
                        Vec::with_capacity(256 * cfg.head_dim),
                    ],
                    idx_k: Vec::with_capacity(256 * cfg.idx_head_dim),
                    blk_k: Vec::new(),
                })),
            }
        }
        Self {
            ple_hist: vec![0.0; ple_hist * hc_w],
            layers,
            _ssm_slab: slab,
            history: Vec::new(),
            pos: 0,
        }
    }
}

#[cfg(feature = "ax8860")]
pub(crate) struct ResProduct {
    pub w: CmmBuf,
    pub scales: CmmBuf,
    pub factors: CmmBuf,
    pub table: CmmBuf,
}

#[cfg(feature = "ax8860")]
impl ResProduct {
    pub(crate) fn from_parts(
        ctx: &Context,
        parts: &[(&[u16], usize)],
        k: usize,
        pad_rows: usize,
        in_phy: u64,
        out_phy: u64,
        threads: usize,
    ) -> Result<Self, String> {
        let total_rows: usize = parts.iter().map(|(_, r)| *r).sum();
        if total_rows > pad_rows {
            return Err(format!("ResProduct rows {total_rows} > pad {pad_rows}"));
        }
        let w_stride = k / 2;
        let s_stride = k.next_multiple_of(512) / 16;
        let mut w = CmmBuf::alloc_cached(ctx, pad_rows * w_stride)?;
        let mut scales = CmmBuf::alloc_cached(ctx, pad_rows * s_stride)?;
        let mut factors = CmmBuf::alloc_cached(ctx, pad_rows * 2)?;
        let w_buf = &mut w.as_mut_slice()[..pad_rows * w_stride];
        let s_buf = &mut scales.as_mut_slice()[..pad_rows * s_stride];
        let f_buf = factors.as_u16_mut(pad_rows);
        let mut row_off = 0usize;
        for &(src, r) in parts {
            if src.len() != r * k {
                return Err(format!("ResProduct part len {} != {}x{}", src.len(), r, k));
            }
            let gs = (max_abs_bf16(src, threads) / (6.0 * 448.0)).max(1e-12);
            pack_bf16_nvfp4(
                src,
                r,
                k,
                r,
                k,
                gs,
                &mut w_buf[row_off * w_stride..(row_off + r) * w_stride],
                &mut s_buf[row_off * s_stride..(row_off + r) * s_stride],
                threads,
            );
            f_buf[row_off..row_off + r].fill(f32_to_bf16(gs));
            row_off += r;
        }
        if row_off < pad_rows {
            w_buf[row_off * w_stride..].fill(0);
            s_buf[row_off * s_stride..].fill(0);
            f_buf[row_off..pad_rows].fill(0);
        }
        w.flush()?;
        scales.flush()?;
        factors.flush()?;
        let mut table = CmmBuf::alloc_cached(ctx, 64)?;
        write_table(
            &mut table,
            &[in_phy, w.phy, scales.phy, factors.phy, out_phy, 0],
        )?;
        Ok(Self {
            w,
            scales,
            factors,
            table,
        })
    }
}

#[cfg(feature = "ax8860")]
pub(crate) struct HcFused {
    pub slab: CmmBuf,
    pub routes: usize,
    pub off_down_w: usize,
    pub off_down_s: usize,
    pub off_up_w: usize,
    pub off_up_s: usize,
    pub off_rt_w: usize,
    pub off_rt_s: usize,
    pub route_gs_a: f32,
    pub route_gs_b: f32,
}

#[cfg(feature = "ax8860")]
impl HcFused {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_gguf(
        ctx: &Context,
        gguf: &GgufFile,
        down_name: &str,
        up_name: &str,
        hc: usize,
        h: usize,
        rank: usize,
        routes: usize,
        part_a: Option<(&[f32], usize)>,
        part_b: Option<(&[f32], usize)>,
        threads: usize,
    ) -> Result<Self, String> {
        let hc_w = hc * h;
        let down_src = gguf.tensor_bf16(down_name)?;
        let up_src = gguf.tensor_bf16(up_name)?;
        if down_src.len() != rank * hc_w || up_src.len() != hc_w * rank {
            return Err(format!("hc shape mismatch for {down_name} / {up_name}"));
        }
        let off_down_w = 128usize;
        let len_down_w = rank * (hc_w / 2);
        let off_down_s = off_down_w + len_down_w;
        let len_down_s = rank * (hc_w / 16);
        let off_up_w = off_down_s + len_down_s;
        let len_up_w = hc_w * (rank / 2);
        let off_up_s = off_up_w + len_up_w;
        let len_up_s = hc_w * (rank.next_multiple_of(512) / 16);
        let off_rt_w = off_up_s + len_up_s;
        let len_rt_w = routes * (h / 2);
        let off_rt_s = off_rt_w + len_rt_w;
        let len_rt_s = routes * (h / 16);
        let total = off_rt_s + len_rt_s;

        let mut slab = CmmBuf::alloc_cached(ctx, total)?;
        let buf = &mut slab.as_mut_slice()[..total];
        buf[..128].fill(0);
        let down_gs = (max_abs_bf16(down_src, threads) / (6.0 * 448.0)).max(1e-12);
        let up_gs = (max_abs_bf16(up_src, threads) / (6.0 * 448.0)).max(1e-12);
        let (dw, rest) = buf[off_down_w..].split_at_mut(len_down_w);
        pack_bf16_nvfp4(
            down_src,
            rank,
            hc_w,
            rank,
            hc_w,
            down_gs,
            dw,
            &mut rest[..len_down_s],
            threads,
        );
        let (uw, rest) = buf[off_up_w..].split_at_mut(len_up_w);
        pack_bf16_nvfp4(
            up_src,
            hc_w,
            rank,
            hc_w,
            rank,
            up_gs,
            uw,
            &mut rest[..len_up_s],
            threads,
        );

        let (mut route_gs_a, mut route_gs_b) = (1.0f32, 1.0f32);
        if routes > 0 {
            let (a_data, rows_a) = part_a.ok_or("part_a required when routes > 0")?;
            let max_a = a_data.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            route_gs_a = (max_a / (6.0 * 448.0)).max(1e-12);
            let mut comb = Vec::with_capacity((rows_a + part_b.map_or(0, |(_, r)| r)) * h);
            comb.extend_from_slice(a_data);
            let mut total_rows = rows_a;
            if let Some((b_data, rows_b)) = part_b {
                let max_b = b_data.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                route_gs_b = (max_b / (6.0 * 448.0)).max(1e-12);
                let rescale = if max_b > 0.0 { max_a / max_b } else { 1.0 };
                comb.extend(b_data.iter().map(|&v| v * rescale));
                total_rows += rows_b;
            }
            let (rw, rest) = buf[off_rt_w..].split_at_mut(len_rt_w);
            pack_f32_nvfp4(
                &comb,
                total_rows,
                h,
                routes,
                h,
                route_gs_a,
                rw,
                &mut rest[..len_rt_s],
            );
        }
        let s0 = f32_to_bf16((1.0 / (hc as f32)) * down_gs).to_le_bytes();
        let s1 = f32_to_bf16(up_gs).to_le_bytes();
        (buf[0], buf[1], buf[32], buf[33]) = (s0[0], s0[1], s1[0], s1[1]);
        slab.flush()?;
        Ok(Self {
            slab,
            routes,
            off_down_w,
            off_down_s,
            off_up_w,
            off_up_s,
            off_rt_w,
            off_rt_s,
            route_gs_a,
            route_gs_b,
        })
    }
}

#[cfg(feature = "ax8860")]
pub(crate) struct CmmExperts {
    pub w: CmmBuf,
    pub scales: CmmBuf,
    pub expert_scales: Vec<f32>,
    pub w_stride: usize,
    pub s_stride: usize,
}

#[cfg(feature = "ax8860")]
impl CmmExperts {
    pub(crate) fn from_gguf(
        ctx: &Context,
        raw: &[u8],
        expert_scales: Vec<f32>,
        num_exp: usize,
        rows: usize,
        k: usize,
        threads: usize,
    ) -> Result<Self, String> {
        let (w_stride, s_stride, raw_stride) =
            (rows * (k / 2), rows * (k / 16), rows * (k / 64) * 36);
        if raw.len() != num_exp * raw_stride {
            return Err(format!(
                "expert raw len {} != {}",
                raw.len(),
                num_exp * raw_stride
            ));
        }
        let mut w = CmmBuf::alloc_cached(ctx, num_exp * w_stride)?;
        let mut scales = CmmBuf::alloc_cached(ctx, num_exp * s_stride)?;
        let nt = threads.max(1).min(num_exp);
        let chunk_e = num_exp.div_ceil(nt);
        std::thread::scope(|sc| {
            let mut w_rem = &mut w.as_mut_slice()[..num_exp * w_stride];
            let mut s_rem = &mut scales.as_mut_slice()[..num_exp * s_stride];
            for t in 0..nt {
                let e0 = t * chunk_e;
                if e0 >= num_exp {
                    break;
                }
                let cnt = (e0 + chunk_e).min(num_exp) - e0;
                let (wp, wn) = w_rem.split_at_mut(cnt * w_stride);
                let (sp, sn) = s_rem.split_at_mut(cnt * s_stride);
                (w_rem, s_rem) = (wn, sn);
                let part = &raw[e0 * raw_stride..(e0 + cnt) * raw_stride];
                sc.spawn(move || unpack_nvfp4(part, wp, sp));
            }
        });
        w.flush()?;
        scales.flush()?;
        Ok(Self {
            w,
            scales,
            expert_scales,
            w_stride,
            s_stride,
        })
    }
}

#[cfg(feature = "ax8860")]
pub(crate) struct SharedExpert {
    pub gu_w: CmmBuf,
    pub gu_s: CmmBuf,
    pub gu_gs: f32,
    pub dn_w: CmmBuf,
    pub dn_s: CmmBuf,
    pub dn_gs: f32,
}

#[cfg(feature = "ax8860")]
impl SharedExpert {
    pub(crate) fn from_bf16(
        ctx: &Context,
        sh_g: &[u16],
        sh_u: &[u16],
        sh_d: &[u16],
        h: usize,
        ffn: usize,
        threads: usize,
    ) -> Result<Self, String> {
        let mut gu_src = Vec::with_capacity(2 * ffn * h);
        gu_src.extend_from_slice(sh_g);
        gu_src.extend_from_slice(sh_u);
        let gu_gs = (max_abs_bf16(&gu_src, threads) / (6.0 * 448.0)).max(1e-12);
        let dn_gs = (max_abs_bf16(sh_d, threads) / (6.0 * 448.0)).max(1e-12);
        let (gu_wb, gu_sb) = (2 * ffn * (h / 2), 2 * ffn * (h / 16));
        let (dn_wb, dn_sb) = (h * (ffn / 2), h * (ffn.next_multiple_of(512) / 16));
        let mut gu_w = CmmBuf::alloc_cached(ctx, gu_wb)?;
        let mut gu_s = CmmBuf::alloc_cached(ctx, gu_sb)?;
        let mut dn_w = CmmBuf::alloc_cached(ctx, dn_wb)?;
        let mut dn_s = CmmBuf::alloc_cached(ctx, dn_sb)?;
        pack_bf16_nvfp4(
            &gu_src,
            2 * ffn,
            h,
            2 * ffn,
            h,
            gu_gs,
            &mut gu_w.as_mut_slice()[..gu_wb],
            &mut gu_s.as_mut_slice()[..gu_sb],
            threads,
        );
        pack_bf16_nvfp4(
            sh_d,
            h,
            ffn,
            h,
            ffn,
            dn_gs,
            &mut dn_w.as_mut_slice()[..dn_wb],
            &mut dn_s.as_mut_slice()[..dn_sb],
            threads,
        );
        gu_w.flush()?;
        gu_s.flush()?;
        dn_w.flush()?;
        dn_s.flush()?;
        Ok(Self {
            gu_w,
            gu_s,
            gu_gs,
            dn_w,
            dn_s,
            dn_gs,
        })
    }
}

#[cfg(feature = "ax8860")]
pub(crate) struct ResMixBlock {
    pub norm: Vec<f32>,
    pub hc: HcFused,
    pub table: CmmBuf,
}

#[cfg(feature = "ax8860")]
impl ResMixBlock {
    pub(crate) fn new(
        ctx: &Context,
        norm: Vec<f32>,
        hc: HcFused,
        x_phy: u64,
        y_phy: u64,
        scores_phy: u64,
        parts_phy: u64,
    ) -> Result<Self, String> {
        let mut table = CmmBuf::alloc_cached(ctx, 128)?;
        let base = hc.slab.phy;
        if hc.routes > 0 {
            write_table(
                &mut table,
                &[
                    x_phy,
                    base,
                    base + hc.off_down_w as u64,
                    base + hc.off_down_s as u64,
                    base + hc.off_up_w as u64,
                    base + hc.off_up_s as u64,
                    base + hc.off_rt_w as u64,
                    base + hc.off_rt_s as u64,
                    y_phy,
                    scores_phy,
                    parts_phy,
                ],
            )?;
        } else {
            write_table(
                &mut table,
                &[
                    x_phy,
                    base,
                    base + hc.off_down_w as u64,
                    base + hc.off_down_s as u64,
                    base + hc.off_up_w as u64,
                    base + hc.off_up_s as u64,
                    y_phy,
                    parts_phy,
                ],
            )?;
        }
        Ok(Self { norm, hc, table })
    }
}

#[cfg(feature = "ax8860")]
pub(crate) struct ResLmHead {
    pub w: CmmBuf,
    pub scales: CmmBuf,
    pub factors: CmmBuf,
}

#[cfg(feature = "ax8860")]
impl ResLmHead {
    pub(crate) fn from_bf16(
        ctx: &Context,
        raw: &[u16],
        vocab: usize,
        h: usize,
        threads: usize,
    ) -> Result<Self, String> {
        let pad_rows = LM_CHUNKS * LM_CHUNK_ROWS;
        let (ws, ss) = (h / 2, h / 16);
        let gs = (max_abs_bf16(raw, threads) / (6.0 * 448.0)).max(1e-12);
        let mut w = CmmBuf::alloc_cached(ctx, pad_rows * ws)?;
        let mut scales = CmmBuf::alloc_cached(ctx, pad_rows * ss)?;
        let mut factors = CmmBuf::alloc_cached(ctx, pad_rows * 2)?;
        pack_bf16_nvfp4(
            raw,
            vocab,
            h,
            pad_rows,
            h,
            gs,
            &mut w.as_mut_slice()[..pad_rows * ws],
            &mut scales.as_mut_slice()[..pad_rows * ss],
            threads,
        );
        let fb = factors.as_u16_mut(pad_rows);
        fb[..vocab].fill(f32_to_bf16(gs));
        fb[vocab..pad_rows].fill(0);
        w.flush()?;
        scales.flush()?;
        factors.flush()?;
        Ok(Self { w, scales, factors })
    }

    pub(crate) fn chunk_addrs(&self, h: usize) -> Vec<(u64, u64, u64)> {
        let (cw, cs, cf) = (
            (LM_CHUNK_ROWS * (h / 2)) as u64,
            (LM_CHUNK_ROWS * (h / 16)) as u64,
            (LM_CHUNK_ROWS * 2) as u64,
        );
        (0..LM_CHUNKS)
            .map(|c| {
                (
                    self.w.phy + c as u64 * cw,
                    self.scales.phy + c as u64 * cs,
                    self.factors.phy + c as u64 * cf,
                )
            })
            .collect()
    }
}

#[cfg(feature = "ax8860")]
pub(crate) struct ResPle {
    pub kv_proj: ResProduct,
    pub conv: Vec<f32>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
}

#[cfg(feature = "ax8860")]
pub(crate) struct ResGdn {
    pub in_proj: ResProduct,
    pub out_proj: ResProduct,
    pub conv1d: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub ssm_a: Vec<f32>,
    pub norm: Vec<f32>,
}

#[cfg(feature = "ax8860")]
pub(crate) struct ResFullAttn {
    pub in_proj: ResProduct,
    pub out_proj: ResProduct,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub idx_q_norm: Vec<f32>,
    pub idx_k_norm: Vec<f32>,
}

#[cfg(feature = "ax8860")]
pub(crate) enum ResMixer {
    Linear(ResGdn),
    Full(ResFullAttn),
}

#[cfg(feature = "ax8860")]
pub(crate) struct LayerWeights {
    pub ple: Option<ResPle>,
    pub attn_mix: ResMixBlock,
    pub attn_inject: Vec<u16>,
    pub mixer: ResMixer,
    pub mlp_mix: ResMixBlock,
    pub mlp_inject: Vec<u16>,
    pub experts_gu: CmmExperts,
    pub experts_dn: CmmExperts,
    pub shared_full: SharedExpert,
}

#[cfg(feature = "ax8860")]
pub(crate) struct GdnSlot {
    pub raw_cmm: CmmBuf,
    pub kq_cmm: CmmBuf,
    pub delta_cmm: CmmBuf,
    pub log2g_cmm: CmmBuf,
    pub in_table: CmmBuf,
    pub conv_table: CmmBuf,
    pub state_table: CmmBuf,
    pub solve_table: CmmBuf,
}

#[cfg(feature = "ax8860")]
pub(crate) struct StepLayer {
    pub _attn_norm: CmmBuf,
    pub _attn_inj: CmmBuf,
    pub attn_step: CmmBuf,
    pub _mlp_norm: CmmBuf,
    pub _mlp_inj: CmmBuf,
    pub mlp_step: CmmBuf,
    pub gdn_st: Option<CmmBuf>,
    pub gdn_chist: Option<CmmBuf>,
    pub _gdn_cw: Option<CmmBuf>,
    pub _gdn_dt: Option<CmmBuf>,
    pub _gdn_sa: Option<CmmBuf>,
    pub _gdn_norm: Option<CmmBuf>,
    pub gdn_slots: Option<[GdnSlot; 2]>,
    pub qsa_k: Option<CmmBuf>,
    pub qsa_v: Option<CmmBuf>,
    pub _qsa_qn: Option<CmmBuf>,
    pub qsa_table: Option<CmmBuf>,
}

#[cfg(feature = "ax8860")]
pub(crate) struct ResScratch {
    pub in_2048: CmmBuf,
    pub in_4096: CmmBuf,
    pub in_8192: CmmBuf,
    pub hyper_cmm: CmmBuf,
    pub gains_a: CmmBuf,
    pub gains_b: CmmBuf,
    pub gains_zero: CmmBuf,
    pub zeros_2048: CmmBuf,
    pub gain_parts: CmmBuf,
    pub dummy_inj: CmmBuf,
    pub hc_y: CmmBuf,
    pub hc_parts: CmmBuf,
    pub hc_scores: CmmBuf,
    pub out_12800: CmmBuf,
    pub out_10240: CmmBuf,
    pub out_2048: CmmBuf,
    pub gdn_v: CmmBuf,
    pub sk_sq_out: CmmBuf,
    pub qsa_vis: CmmBuf,
    pub qsa_cos: CmmBuf,
    pub qsa_sin: CmmBuf,
    pub moe_y: CmmBuf,
    pub moe_parts: CmmBuf,
    pub lm_out: [CmmBuf; 2],
}

#[cfg(feature = "ax8860")]
impl ResScratch {
    pub(crate) fn new(ctx: &Context) -> Result<Self, String> {
        let zeroed = |sz: usize| -> Result<CmmBuf, String> {
            let mut b = CmmBuf::alloc_cached(ctx, sz)?;
            b.as_mut_slice().fill(0);
            b.flush()?;
            Ok(b)
        };
        let inv = |sz: usize| -> Result<CmmBuf, String> {
            let b = CmmBuf::alloc_cached(ctx, sz)?;
            b.invalidate()?;
            Ok(b)
        };
        Ok(Self {
            in_2048: CmmBuf::alloc_cached(ctx, MAX_BATCH * 2048 * 2)?,
            in_4096: CmmBuf::alloc_cached(ctx, MAX_BATCH * 4096 * 2)?,
            in_8192: CmmBuf::alloc_cached(ctx, MAX_BATCH * 8192 * 2)?,
            hyper_cmm: inv(MAX_BATCH * 4 * 2048 * 4)?,
            gains_a: inv(4 * MAX_BATCH * 4)?,
            gains_b: inv(4 * MAX_BATCH * 4)?,
            gains_zero: zeroed(4 * MAX_BATCH * 4)?,
            zeros_2048: zeroed(MAX_BATCH * 2048 * 2)?,
            gain_parts: CmmBuf::alloc_cached(ctx, 4 * 4 * MAX_BATCH * 4)?,
            dummy_inj: zeroed(4 * 8192 * 2)?,
            hc_y: inv(MAX_BATCH * 2048 * 2)?,
            hc_parts: inv(4 * MAX_BATCH * 256 * 2)?,
            hc_scores: inv(4 * MAX_BATCH * ROUTER_ROUTES * 2)?,
            out_12800: inv(MAX_BATCH * GDN_OUT_ROWS * 2)?,
            out_10240: inv(MAX_BATCH * QSA_OUT_ROWS * 2)?,
            out_2048: zeroed(MAX_BATCH * 2048 * 2)?,
            gdn_v: inv(32 * MAX_BATCH * 128 * 2)?,
            sk_sq_out: inv(32 * (2 * MAX_BATCH) * 128 * 2)?,
            qsa_vis: zeroed(MAX_BATCH * QSA_CONTEXT * 2)?,
            qsa_cos: zeroed(MAX_BATCH * 32 * 4)?,
            qsa_sin: zeroed(MAX_BATCH * 32 * 4)?,
            moe_y: zeroed(MAX_BATCH * 2048 * 2)?,
            moe_parts: inv(4 * MAX_BATCH * 2048 * 4)?,
            lm_out: [
                inv(MAX_BATCH * LM_CHUNK_ROWS * 2)?,
                inv(MAX_BATCH * LM_CHUNK_ROWS * 2)?,
            ],
        })
    }
}
