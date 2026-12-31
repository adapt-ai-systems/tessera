//! High-speed CPU helpers for DeepSeek-V4.1-Flash on Cortex-A55.

#[cfg(feature = "ax8860")]
use super::ops::RopeTable;
use super::ops::{hc_mixes_from_raw, quant_fp8_e8m0};
#[cfg(feature = "ax8860")]
use super::turbo_proto::SlotStepReq;
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::doorbell::CmmBuf;
#[cfg(feature = "ax8860")]
use tessera_ax8860::qwen4::doorbell::Context;
use tessera_ax8860::qwen4::gguf::{bf16_to_f32, f32_to_bf16};
use tessera_ax8860::qwen4::math::fast_exp;

/// Identity 4x4 matrix for `shifted_hyper_step` pass-through (layer 0 and post-Engram).
pub(crate) const HC_EYE_4X4: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

#[cfg(feature = "ax8860")]
pub(crate) const ATTN_WIN_PAD: usize = 512;
#[cfg(feature = "ax8860")]
pub(crate) const ATTN_SEL_PAD: usize = 512;
#[cfg(feature = "ax8860")]
pub(crate) const ATTN_CTX_PAD: usize = ATTN_WIN_PAD + ATTN_SEL_PAD;
#[cfg(feature = "ax8860")]
pub(crate) const ATTN_HEADS_TP4: usize = 16;
#[cfg(feature = "ax8860")]
pub(crate) const OFF_HC_POST: usize = 0;
#[cfg(feature = "ax8860")]
pub(crate) const OFF_HC_COMB: usize = 256;
#[cfg(feature = "ax8860")]
pub(crate) const OFF_HC_PRE: usize = 1280;
#[cfg(feature = "ax8860")]
pub(crate) const OFF_HC_RAW: usize = 0;
#[cfg(feature = "ax8860")]
pub(crate) const OFF_HC_SQ: usize = 8192;
#[cfg(feature = "ax8860")]
pub(crate) const OFF_HC_XSQ: usize = 8704;
#[cfg(feature = "ax8860")]
pub(crate) const OFF_PLAIN_COS: usize = 0;
#[cfg(feature = "ax8860")]
pub(crate) const OFF_PLAIN_SINF: usize = 4096;
#[cfg(feature = "ax8860")]
pub(crate) const OFF_PLAIN_SINI: usize = 8192;
#[cfg(feature = "ax8860")]
pub(crate) const OFF_YARN_COS: usize = 12288;
#[cfg(feature = "ax8860")]
pub(crate) const OFF_YARN_SINF: usize = 16384;
#[cfg(feature = "ax8860")]
pub(crate) const OFF_YARN_SINI: usize = 20480;

#[cfg(feature = "ax8860")]
pub(crate) struct KvCmmSlot {
    pub(crate) win_kv: CmmBuf,
    pub(crate) comp_kv: CmmBuf,
}

#[cfg(feature = "ax8860")]
pub(crate) fn upload_f32_cmm(ctx: &Context, data: &[f32]) -> Result<CmmBuf, String> {
    let bytes = (data.len() * 4).max(64);
    let mut buf = CmmBuf::alloc_cached(ctx, bytes)?;
    buf.as_mut_slice().fill(0);
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), buf.vir as *mut f32, data.len());
    }
    buf.flush_fast(bytes)?;
    Ok(buf)
}

#[cfg(feature = "ax8860")]
pub(crate) fn alloc_zero_cached(ctx: &Context, bytes: usize) -> Result<CmmBuf, String> {
    let mut buf = CmmBuf::alloc_cached(ctx, bytes)?;
    buf.as_mut_slice().fill(0);
    buf.flush_fast(bytes)?;
    Ok(buf)
}

#[cfg(feature = "ax8860")]
pub(crate) fn at_scratch_offs(batch: usize) -> (usize, usize, usize) {
    let parts = 4 * ATTN_HEADS_TP4 * batch * super::doorbell::DS41_KV_DIM * 4;
    let tops = (4 * ATTN_HEADS_TP4 * batch * 4).next_multiple_of(512);
    (0, parts, parts + tops)
}

#[cfg(feature = "ax8860")]
pub(crate) struct DynCmm {
    pub(crate) hyper: CmmBuf,
    pub(crate) hc_ctrl: CmmBuf,
    pub(crate) hc_mixes: CmmBuf,
    pub(crate) hc_scratch: CmmBuf,
    pub(crate) rope_ctrl: CmmBuf,
    pub(crate) hid: CmmBuf,
    pub(crate) qrank: CmmBuf,
    pub(crate) qmid: CmmBuf,
    pub(crate) kvmid: CmmBuf,
    pub(crate) q: CmmBuf,
    pub(crate) o: CmmBuf,
    pub(crate) kv: CmmBuf,
    pub(crate) idxq: CmmBuf,
    pub(crate) attn_order: CmmBuf,
    pub(crate) attn_mask: CmmBuf,
    pub(crate) attn_scratch: CmmBuf,
    pub(crate) ao_mid: CmmBuf,
    pub(crate) eng_in: CmmBuf,
    pub(crate) eng_out: CmmBuf,
    pub(crate) logits: CmmBuf,
    pub(crate) out_hid: CmmBuf,
    pub(crate) moe_parts: CmmBuf,
    pub(crate) tbl: CmmBuf,
}

#[cfg(feature = "ax8860")]
impl DynCmm {
    pub(crate) fn alloc(ctx: &Context, alloc_b: usize, out_hid: CmmBuf) -> Result<Self, String> {
        use super::doorbell::{
            DS41_ENGRAM_CHUNK, DS41_ENGRAM_IN, DS41_HIDDEN, DS41_IDX_OUT, DS41_KV_DIM,
            DS41_O_TP4_IN, DS41_Q_RANK_PAD, DS41_Q_RANK_RAW, DS41_Q_TP4, DS41_VOCAB_CHUNK,
        };
        Ok(Self {
            hyper: CmmBuf::alloc_cached(ctx, alloc_b * 4 * DS41_HIDDEN * 4)?,
            hc_ctrl: CmmBuf::alloc_cached(ctx, 2048)?,
            hc_mixes: CmmBuf::alloc_cached(ctx, (alloc_b * 24 * 4).max(1024))?,
            hc_scratch: CmmBuf::alloc_cached(ctx, 16384)?,
            rope_ctrl: CmmBuf::alloc_cached(ctx, 24576)?,
            hid: CmmBuf::alloc_cached(ctx, alloc_b * DS41_HIDDEN * 2)?,
            qrank: alloc_zero_cached(ctx, alloc_b * DS41_Q_RANK_PAD * 2)?,
            qmid: CmmBuf::alloc_cached(ctx, alloc_b * DS41_Q_RANK_RAW * 2)?,
            kvmid: CmmBuf::alloc_cached(ctx, alloc_b * DS41_KV_DIM * 2)?,
            q: CmmBuf::alloc_cached(ctx, alloc_b * DS41_Q_TP4 * 2)?,
            o: alloc_zero_cached(ctx, alloc_b * DS41_Q_TP4 * 2)?,
            kv: CmmBuf::alloc_cached(ctx, alloc_b * DS41_KV_DIM * 2)?,
            idxq: CmmBuf::alloc_cached(ctx, alloc_b * DS41_IDX_OUT * 2)?,
            attn_order: CmmBuf::alloc_cached(ctx, ATTN_SEL_PAD * 4)?,
            attn_mask: CmmBuf::alloc_cached(ctx, alloc_b * ATTN_CTX_PAD * 4)?,
            attn_scratch: CmmBuf::alloc_cached(
                ctx,
                at_scratch_offs(alloc_b).2
                    + (4 * ATTN_HEADS_TP4 * alloc_b * 4).next_multiple_of(1024),
            )?,
            ao_mid: CmmBuf::alloc_cached(ctx, alloc_b * DS41_O_TP4_IN * 2)?,
            eng_in: CmmBuf::alloc_cached(ctx, alloc_b * DS41_ENGRAM_IN * 2)?,
            eng_out: CmmBuf::alloc_cached(ctx, alloc_b * DS41_ENGRAM_CHUNK * 2)?,
            logits: CmmBuf::alloc_cached(ctx, alloc_b * DS41_VOCAB_CHUNK * 2)?,
            out_hid,
            moe_parts: CmmBuf::alloc_cached(ctx, 4 * alloc_b * DS41_HIDDEN * 4)?,
            tbl: CmmBuf::alloc_uncached(ctx, 1024)?,
        })
    }
}

#[cfg(feature = "ax8860")]
pub(crate) struct StaticCmm {
    pub(crate) norms: CmmBuf,
    pub(crate) qnorms: CmmBuf,
    pub(crate) kvnorms: CmmBuf,
    pub(crate) sinks: CmmBuf,
    pub(crate) attn_scale: CmmBuf,
    pub(crate) rope_swap: CmmBuf,
}

#[cfg(feature = "ax8860")]
impl StaticCmm {
    pub(crate) fn upload(
        ctx: &Context,
        cfg: &super::weights::Ds41Config,
        cpu_layers: &[super::turbo_proto::CpuLayer],
        final_norm: &[f32],
    ) -> Result<Self, String> {
        use super::doorbell::{DS41_HIDDEN, DS41_KV_DIM, DS41_Q_RANK_RAW};
        let mut norms_flat = Vec::with_capacity((2 * cfg.n_layers + 1) * DS41_HIDDEN);
        let mut qnorms_flat = Vec::with_capacity(cfg.n_layers * DS41_Q_RANK_RAW);
        let mut kvnorms_flat = Vec::with_capacity(cfg.n_layers * DS41_KV_DIM);
        let mut sinks_flat = Vec::with_capacity(cfg.n_layers * ATTN_HEADS_TP4);
        for cw in cpu_layers {
            norms_flat.extend_from_slice(&cw.attn_norm);
            norms_flat.extend_from_slice(&cw.ffn_norm);
            qnorms_flat.extend_from_slice(&cw.q_norm);
            kvnorms_flat.extend_from_slice(&cw.kv_norm);
            sinks_flat.extend_from_slice(&cw.attn_sink[..ATTN_HEADS_TP4]);
        }
        norms_flat.extend_from_slice(final_norm);
        Ok(Self {
            norms: upload_f32_cmm(ctx, &norms_flat)?,
            qnorms: upload_f32_cmm(ctx, &qnorms_flat)?,
            kvnorms: upload_f32_cmm(ctx, &kvnorms_flat)?,
            sinks: upload_f32_cmm(ctx, &sinks_flat)?,
            attn_scale: upload_f32_cmm(ctx, &[(cfg.head_dim as f32).sqrt().recip()])?,
            rope_swap: build_rope_swap_cmm(ctx, cfg.rope_head_dim)?,
        })
    }
}

#[cfg(feature = "ax8860")]
pub(crate) struct KvInit {
    pub(crate) slots: Vec<super::weights::KvCaches>,
    pub(crate) kv_cmm: Vec<KvCmmSlot>,
    pub(crate) kv_src_idx: Vec<usize>,
}

#[cfg(feature = "ax8860")]
pub(crate) fn alloc_kv_slots(
    ctx: &Context,
    cfg: &super::weights::Ds41Config,
    max_batch: usize,
    max_seq: usize,
    max_seq_pad: usize,
) -> Result<KvInit, String> {
    use super::doorbell::DS41_KV_DIM;
    let mut kv_src_idx = vec![0usize; cfg.n_layers.max(1)];
    for (idx, &sl) in cfg.kv_source_layers.iter().enumerate() {
        if sl < kv_src_idx.len() {
            kv_src_idx[sl] = idx;
        }
    }
    let n_kv_src = cfg.kv_source_layers.len().max(1);
    let mut slots = Vec::with_capacity(max_batch);
    let mut kv_cmm = Vec::with_capacity(max_batch);
    for _ in 0..max_batch {
        slots.push(super::weights::KvCaches::new(cfg, max_seq));
        let win_kv = alloc_zero_cached(ctx, cfg.n_layers * ATTN_WIN_PAD * DS41_KV_DIM * 2)?;
        let comp_kv = alloc_zero_cached(ctx, n_kv_src * max_seq_pad * DS41_KV_DIM * 2)?;
        kv_cmm.push(KvCmmSlot { win_kv, comp_kv });
    }
    Ok(KvInit {
        slots,
        kv_cmm,
        kv_src_idx,
    })
}

#[cfg(feature = "ax8860")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_hc_mixes_par(
    pool: &tessera_ax8860::qwen4::pool::ThreadPool,
    buf: &CmmBuf,
    n: usize,
    hc_scale: &[f32; 3],
    hc_base: &[f32],
    hc_mult: usize,
    sinkhorn_iters: usize,
    hc_eps: f32,
    pre: &mut [[f32; 4]],
    post: &mut [[f32; 4]],
    comb_t: &mut [[f32; 16]],
) {
    if n <= 1 {
        read_hc_mixes_buf(
            buf,
            n,
            hc_scale,
            hc_base,
            hc_mult,
            sinkhorn_iters,
            hc_eps,
            pre,
            post,
            comb_t,
        );
        return;
    }
    let mix_hc = 24usize;
    let _ = buf.inval_fast(n * mix_hc * 4);
    let src_ptr = buf.vir as usize;
    let pre_ptr = pre.as_mut_ptr() as usize;
    let post_ptr = post.as_mut_ptr() as usize;
    let comb_ptr = comb_t.as_mut_ptr() as usize;
    pool.parallel_n(n.min(8), |tid, nt| {
        for b in (tid..n).step_by(nt) {
            unsafe {
                let s = std::slice::from_raw_parts((src_ptr as *const f32).add(b * mix_hc), mix_hc);
                hc_mixes_raw(
                    s,
                    hc_scale,
                    hc_base,
                    hc_mult,
                    sinkhorn_iters,
                    hc_eps,
                    &mut *(pre_ptr as *mut [f32; 4]).add(b),
                    &mut *(post_ptr as *mut [f32; 4]).add(b),
                    &mut *(comb_ptr as *mut [f32; 16]).add(b),
                );
            }
        }
    });
}

#[cfg(feature = "ax8860")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_hc_mixes_buf(
    buf: &CmmBuf,
    n: usize,
    hc_scale: &[f32; 3],
    hc_base: &[f32],
    hc_mult: usize,
    sinkhorn_iters: usize,
    hc_eps: f32,
    pre: &mut [[f32; 4]],
    post: &mut [[f32; 4]],
    comb_t: &mut [[f32; 16]],
) {
    let mix_hc = 24usize;
    let _ = buf.inval_fast(n * mix_hc * 4);
    let src = unsafe { std::slice::from_raw_parts(buf.vir as *const f32, n * mix_hc) };
    for b in 0..n {
        hc_mixes_raw(
            &src[b * mix_hc..(b + 1) * mix_hc],
            hc_scale,
            hc_base,
            hc_mult,
            sinkhorn_iters,
            hc_eps,
            &mut pre[b],
            &mut post[b],
            &mut comb_t[b],
        );
    }
}

#[cfg(feature = "ax8860")]
pub(crate) fn build_rope_swap_cmm(ctx: &Context, rope_dim: usize) -> Result<CmmBuf, String> {
    let bytes = 128 * rope_dim * 2;
    let mut buf = CmmBuf::alloc_cached(ctx, bytes)?;
    let sw = buf.as_u16_mut(128 * rope_dim);
    sw.fill(0);
    let one = f32_to_bf16(1.0);
    for r in 0..rope_dim {
        sw[r * rope_dim + (r ^ 1)] = one;
    }
    buf.flush_fast(bytes)?;
    Ok(buf)
}

#[cfg(feature = "ax8860")]
pub(crate) fn write_hc_ctrl_buf(
    buf: &mut CmmBuf,
    b_exec: usize,
    n: usize,
    post: &[[f32; 4]],
    comb_t: &[[f32; 16]],
    pre: &[[f32; 4]],
) {
    let base = buf.vir as *mut u8;
    unsafe {
        let p_post = base.add(OFF_HC_POST) as *mut f32;
        let p_comb = base.add(OFF_HC_COMB) as *mut f32;
        let p_pre = base.add(OFF_HC_PRE) as *mut f32;
        for b in 0..b_exec {
            let (po, cb, pr) = if b < n {
                (&post[b], &comb_t[b], &pre[b])
            } else {
                (&[0.0f32; 4], &HC_EYE_4X4, &[1.0f32, 0.0, 0.0, 0.0])
            };
            std::ptr::copy_nonoverlapping(po.as_ptr(), p_post.add(b * 4), 4);
            std::ptr::copy_nonoverlapping(cb.as_ptr(), p_comb.add(b * 16), 16);
            std::ptr::copy_nonoverlapping(pr.as_ptr(), p_pre.add(b * 4), 4);
        }
    }
    let _ = buf.flush_fast(OFF_HC_PRE + b_exec * 16);
}

#[cfg(feature = "ax8860")]
pub(crate) fn write_rope_ctrl_buf(
    buf: &mut CmmBuf,
    plain_rope: &RopeTable,
    yarn_rope: &RopeTable,
    reqs: &[SlotStepReq],
    b_exec: usize,
    rd: usize,
) {
    let half = rd / 2;
    let base = buf.vir as *mut u8;
    let fill = |rope: &RopeTable, off_c: usize, off_sf: usize, off_si: usize| unsafe {
        let pc = base.add(off_c) as *mut f32;
        let psf = base.add(off_sf) as *mut f32;
        let psi = base.add(off_si) as *mut f32;
        for b in 0..b_exec {
            let (rc, rs) = if b < reqs.len() {
                rope.slice(reqs[b].pos as usize)
            } else {
                rope.slice(0)
            };
            for j in 0..half {
                let (c, s) = (rc[j], rs[j]);
                *pc.add(b * rd + 2 * j) = c;
                *pc.add(b * rd + 2 * j + 1) = c;
                *psf.add(b * rd + 2 * j) = -s;
                *psf.add(b * rd + 2 * j + 1) = s;
                *psi.add(b * rd + 2 * j) = s;
                *psi.add(b * rd + 2 * j + 1) = -s;
            }
        }
    };
    fill(plain_rope, OFF_PLAIN_COS, OFF_PLAIN_SINF, OFF_PLAIN_SINI);
    fill(yarn_rope, OFF_YARN_COS, OFF_YARN_SINF, OFF_YARN_SINI);
    let _ = buf.flush_fast(OFF_YARN_SINI + b_exec * rd * 4);
}

#[cfg(feature = "ax8860")]
pub(crate) fn upload_sinks_rows(
    ctx: &Context,
    cpu_layers: &[super::turbo_proto::CpuLayer],
    batch: usize,
) -> Result<CmmBuf, String> {
    let mut flat = Vec::with_capacity(cpu_layers.len() * ATTN_HEADS_TP4 * batch);
    for cw in cpu_layers {
        for &s in &cw.attn_sink[..ATTN_HEADS_TP4] {
            for _ in 0..batch {
                flat.push(s);
            }
        }
    }
    upload_f32_cmm(ctx, &flat)
}

#[cfg(feature = "ax8860")]
pub(crate) fn write_attn_meta(
    buf_order: &mut CmmBuf,
    buf_mask: &mut CmmBuf,
    b_exec: usize,
    n_win: usize,
    sel_idxs: &[usize],
) {
    let n_sel = sel_idxs.len().min(ATTN_SEL_PAD);
    let order = unsafe { std::slice::from_raw_parts_mut(buf_order.vir as *mut i32, ATTN_SEL_PAD) };
    for (i, &idx) in sel_idxs.iter().take(n_sel).enumerate() {
        order[i] = idx as i32;
    }
    order[n_sel..ATTN_SEL_PAD].fill(0);
    let mask =
        unsafe { std::slice::from_raw_parts_mut(buf_mask.vir as *mut f32, b_exec * ATTN_CTX_PAD) };
    for b in 0..b_exec {
        let row = &mut mask[b * ATTN_CTX_PAD..(b + 1) * ATTN_CTX_PAD];
        row[..n_win].fill(0.0);
        row[n_win..ATTN_WIN_PAD].fill(-1.0e30);
        row[ATTN_WIN_PAD..ATTN_WIN_PAD + n_sel].fill(0.0);
        row[ATTN_WIN_PAD + n_sel..ATTN_CTX_PAD].fill(-1.0e30);
    }
    let _ = buf_order.flush_fast(ATTN_SEL_PAD * 4);
    let _ = buf_mask.flush_fast(b_exec * ATTN_CTX_PAD * 4);
}

#[cfg(feature = "ax8860")]
pub(crate) fn write_attn_meta_buf(
    buf_order: &mut CmmBuf,
    buf_mask: &mut CmmBuf,
    n_win: usize,
    comp_idxs: &[usize],
) {
    let n_sel = comp_idxs.len().min(ATTN_SEL_PAD);
    let order = unsafe { std::slice::from_raw_parts_mut(buf_order.vir as *mut i32, ATTN_SEL_PAD) };
    for (i, &idx) in comp_idxs.iter().take(n_sel).enumerate() {
        order[i] = idx as i32;
    }
    order[n_sel..ATTN_SEL_PAD].fill(0);
    let mask = unsafe { std::slice::from_raw_parts_mut(buf_mask.vir as *mut f32, ATTN_CTX_PAD) };
    mask[..n_win].fill(0.0);
    mask[n_win..ATTN_WIN_PAD].fill(-1.0e30);
    mask[ATTN_WIN_PAD..ATTN_WIN_PAD + n_sel].fill(0.0);
    mask[ATTN_WIN_PAD + n_sel..ATTN_CTX_PAD].fill(-1.0e30);
    let _ = buf_order.flush_fast(ATTN_SEL_PAD * 4);
    let _ = buf_mask.flush_fast(ATTN_CTX_PAD * 4);
}

/// Computes `pre`, `post`, and transposed `comb_t` for `shifted_hyper_step`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn hc_mixes_raw(
    mixes: &[f32],
    hc_scale: &[f32; 3],
    hc_base: &[f32],
    hc_mult: usize,
    sinkhorn_iters: usize,
    hc_eps: f32,
    pre: &mut [f32; 4],
    post: &mut [f32; 4],
    comb_t: &mut [f32; 16],
) {
    let mut comb = [0.0f32; 16];
    hc_mixes_from_raw(
        mixes,
        hc_scale,
        hc_base,
        hc_mult,
        sinkhorn_iters,
        hc_eps,
        pre,
        post,
        &mut comb,
    );
    for s in 0..4usize {
        for j in 0..4usize {
            comb_t[s * 4 + j] = comb[j * 4 + s];
        }
    }
}

/// Applies E8M0 32-element block FP8 round-trip on BF16 rows.
pub(crate) fn quant_fp8_row(src: &[u16], dst: &mut [u16]) {
    let mut tmp = [0.0f32; 512];
    let n = src.len().min(tmp.len()).min(dst.len());
    for i in 0..n {
        tmp[i] = bf16_to_f32(src[i]);
    }
    quant_fp8_e8m0(&mut tmp[..n], 32);
    for i in 0..n {
        dst[i] = f32_to_bf16(tmp[i]);
    }
}

#[inline(always)]
fn fast_ln(x: f32) -> f32 {
    let bits = x.to_bits();
    let e = ((bits >> 23) as i32) - 127;
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    // Range-reduced `ln(m)` approximation around `1.0`.
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let lm = 2.0 * y * (1.0 + y2 * (0.333_333_34 + y2 * 0.2));
    (e as f32) * std::f32::consts::LN_2 + lm
}

/// Zero-alloc sqrt-softplus `noaux_tc` router from BF16 logits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn route_gate_bf16(
    logits_bf16: &[u16],
    bias: &[f32],
    n_experts: usize,
    top_k: usize,
    gate_temp: f32,
    norm_topk: bool,
    route_scale: f32,
    guard_experts: &[usize],
    is_bos: bool,
) -> ([usize; 16], [f32; 16], usize) {
    let inv_t = 1.0 / gate_temp;
    let mut scores = [0.0f32; 512];
    let mut biased = [0.0f32; 512];
    for e in 0..n_experts {
        let z = bf16_to_f32(logits_bf16[e]) * inv_t;
        let sp = if z > 20.0 {
            z
        } else if z < -20.0 {
            fast_exp(z)
        } else {
            fast_ln(1.0f32 + fast_exp(z))
        };
        let sc = sp.max(0.0).sqrt();
        scores[e] = sc;
        biased[e] = sc + bias[e];
    }
    if !is_bos {
        for &ge in guard_experts {
            if ge < n_experts {
                biased[ge] -= 10_000.0;
            }
        }
    }
    let mut top_ids = [0usize; 16];
    let mut top_b = [f32::NEG_INFINITY; 16];
    let k = top_k.min(16).min(n_experts);
    for (e, &bv) in biased[..n_experts].iter().enumerate() {
        if bv <= top_b[k - 1] {
            continue;
        }
        let mut pos = k - 1;
        while pos > 0 && bv > top_b[pos - 1] {
            top_b[pos] = top_b[pos - 1];
            top_ids[pos] = top_ids[pos - 1];
            pos -= 1;
        }
        top_b[pos] = bv;
        top_ids[pos] = e;
    }
    let mut top_wts = [0.0f32; 16];
    let mut wsum = 0.0f32;
    for i in 0..k {
        let w = scores[top_ids[i]];
        top_wts[i] = w;
        wsum += w;
    }
    let scale = if norm_topk && k > 1 {
        route_scale / (wsum + 1e-20)
    } else {
        route_scale
    };
    for w in &mut top_wts[..k] {
        *w *= scale;
    }
    (top_ids, top_wts, k)
}

/// Opens plain or 4-chip C2C resident doorbell from config.
#[cfg(feature = "ax8860")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_turbo_doorbell(
    npu_ctx: &Context,
    ch: &std::sync::Arc<crate::axcl_rt::DeviceWorkerChannel>,
    cmsg: &super::turbo_proto::TurboConfigMsg,
    rank: usize,
    world: usize,
    max_batch: usize,
    out_phy: u64,
    out_bytes: usize,
    cache_dir: Option<std::path::PathBuf>,
) -> Result<super::turbo_doorbell::TurboDoorbell, String> {
    use super::turbo_proto::{COMM_C2C, MSG_C2C_TABLE, Reader, decode_c2c_table, encode_c2c_hello};
    if cmsg.comm_mode != COMM_C2C {
        return super::turbo_doorbell::TurboDoorbell::start_plain(
            npu_ctx, cache_dir, max_batch, cmsg.mtp, &cmsg.tune,
        );
    }
    let ch_c = std::sync::Arc::clone(ch);
    super::turbo_doorbell::TurboDoorbell::start_c2c(
        npu_ctx,
        rank,
        world,
        cmsg.c2c_channels,
        max_batch,
        cmsg.mtp,
        &cmsg.tune,
        out_phy,
        out_bytes,
        cmsg.require_1hop,
        |local_ep| {
            ch_c.send_framed(&encode_c2c_hello(0, local_ep))?;
            let resp = ch_c.recv_framed()?;
            let mut rd = Reader::new(&resp);
            let op = rd.u8()?;
            if op != MSG_C2C_TABLE {
                return Err(format!("expected MSG_C2C_TABLE, got {op:#x}"));
            }
            Ok(decode_c2c_table(&mut rd)?.1)
        },
    )
}

/// Runs Engram projections and adds gated residual to `hyper`.
#[cfg(feature = "ax8860")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_engram_on_hyper(
    pool: &tessera_ax8860::qwen4::pool::ThreadPool,
    db: &mut super::turbo_doorbell::TurboDoorbell,
    b: &mut DynCmm,
    cfg: &super::weights::Ds41Config,
    pw: &super::turbo_proto::PhyLayer,
    cw: &super::turbo_proto::CpuLayer,
    eslot: usize,
    reqs: &[SlotStepReq],
    b_exec: usize,
    prof: &mut super::turbo_proto::StepProf,
) -> Result<(), String> {
    use super::doorbell::{DS41_ENGRAM_CHUNK, DS41_ENGRAM_CHUNKS, DS41_ENGRAM_IN};
    use tessera_ax8860::qwen4::math::{sigmoid, signed_sqrt};
    let t0 = std::time::Instant::now();
    let (n, dim, hc_mult, eps) = (reqs.len(), cfg.dim, cfg.hc_mult, cfg.norm_eps);
    let mut keys = vec![vec![0u16; hc_mult * dim]; n];
    let mut vals = vec![vec![0u16; dim]; n];
    {
        let eng_in = b.eng_in.as_u16_mut(b_exec * DS41_ENGRAM_IN);
        eng_in.fill(0);
        for row in 0..n {
            eng_in[row * DS41_ENGRAM_IN..(row + 1) * DS41_ENGRAM_IN]
                .copy_from_slice(&reqs[row].engrams[eslot]);
        }
    }
    b.eng_in.flush_fast(b_exec * DS41_ENGRAM_IN * 2)?;
    for ch in 0..DS41_ENGRAM_CHUNKS {
        db.exec_mxfp8(&mut b.tbl, 6, b.eng_in.phy, pw.eng_wkv[ch], b.eng_out.phy)?;
        b.eng_out.inval_fast(b_exec * DS41_ENGRAM_CHUNK * 2)?;
        let out = b.eng_out.as_u16_mut(b_exec * DS41_ENGRAM_CHUNK);
        for row in 0..n {
            let sl = &out[row * DS41_ENGRAM_CHUNK..(row + 1) * DS41_ENGRAM_CHUNK];
            if ch < hc_mult {
                keys[row][ch * dim..(ch + 1) * dim].copy_from_slice(sl);
            } else {
                vals[row].copy_from_slice(sl);
            }
        }
    }
    let h_bytes = b_exec * hc_mult * dim * 4;
    b.hyper.inval_fast(h_bytes)?;
    let h_ptr = b.hyper.vir as usize;
    let total_streams = n * hc_mult;
    let inv_sqrt_d = (dim as f32).sqrt().recip();
    pool.parallel_n(total_streams.min(8), |tid, nt| {
        for idx in (tid..total_streams).step_by(nt) {
            let row = idx / hc_mult;
            let c = idx % hc_mult;
            let hc_off = c * dim;
            let hs = unsafe {
                std::slice::from_raw_parts_mut(
                    (h_ptr as *mut f32).add((row * hc_mult + c) * dim),
                    dim,
                )
            };
            let ks = &keys[row][hc_off..hc_off + dim];
            let vs = &vals[row];
            let qw = &cw.eng_q[hc_off..hc_off + dim];
            let kw = &cw.eng_k[hc_off..hc_off + dim];
            let (mut h_ss, mut k_ss, mut dot) = (0.0f32, 0.0f32, 0.0f32);
            for d in 0..dim {
                let hv = hs[d];
                let kv = bf16_to_f32(ks[d]);
                h_ss += hv * hv;
                k_ss += kv * kv;
                dot += hv * qw[d] * kw[d] * kv;
            }
            let rstd =
                (h_ss / dim as f32 + eps).sqrt().recip() * (k_ss / dim as f32 + eps).sqrt().recip();
            let gate = sigmoid(signed_sqrt(dot * rstd * inv_sqrt_d));
            for d in 0..dim {
                hs[d] += gate * bf16_to_f32(vs[d]);
            }
        }
    });
    b.hyper.flush_fast(h_bytes)?;
    prof.engram += t0.elapsed().as_secs_f64() * 1e3;
    Ok(())
}

/// Runs compressed-KV pooling, indexer update, and top-k selection.
#[cfg(feature = "ax8860")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_sparse_comp_idx(
    pool: &tessera_ax8860::qwen4::pool::ThreadPool,
    db: &mut super::turbo_doorbell::TurboDoorbell,
    b: &mut DynCmm,
    cfg: &super::weights::Ds41Config,
    pw: &super::turbo_proto::PhyLayer,
    cw: &super::turbo_proto::CpuLayer,
    slots: &mut [super::weights::KvCaches],
    kv_cmm: &mut [KvCmmSlot],
    kv_src_idx: &[usize],
    yarn_rope: &RopeTable,
    mtp_pool_snaps: Option<&mut Vec<super::weights::KvPoolSnap>>,
    l: usize,
    reqs: &[SlotStepReq],
    b_exec: usize,
    max_seq_pad: usize,
    same_slot_causal: bool,
    idx_ran: bool,
    prof: &mut super::turbo_proto::StepProf,
) -> Result<Vec<Vec<usize>>, String> {
    use super::doorbell::DS41_HIDDEN;
    use super::ops::{apply_rope_interleaved, quant_fp4_act, rms_norm_f32};
    use tessera_ax8860::qwen4::math::{bf16_to_f32_slice, f32_to_bf16_slice};
    let (n, hd, eps, rd, ratio) = (
        reqs.len(),
        cfg.head_dim,
        cfg.norm_eps,
        cfg.rope_head_dim,
        cfg.compress_ratios[l],
    );
    let mut topk_rows: Vec<Vec<usize>> = Vec::new();
    let t_ci = std::time::Instant::now();
    let mut latents: Vec<Option<Vec<f32>>> = vec![None; n];
    if let Some(cwkv) = pw.comp_wkv {
        db.exec_mxfp8(&mut b.tbl, 2, b.hid.phy, cwkv, b.kv.phy)?;
        b.kv.inval_fast(b_exec * hd * 2)?;
        let mut ckv_all = vec![vec![0.0f32; hd]; n];
        {
            let kv_raw = b.kv.as_u16_mut(b_exec * hd);
            for r in 0..n {
                bf16_to_f32_slice(&kv_raw[r * hd..(r + 1) * hd], &mut ckv_all[r]);
            }
        }
        if ratio == 1 {
            let cn = cw.comp_norm.as_ref().unwrap();
            for r in 0..n {
                let mut lat = vec![0.0f32; hd];
                rms_norm_f32(&ckv_all[r], cn, eps, &mut lat);
                latents[r] = Some(lat);
                slots[reqs[r].slot_id as usize].shared_comp_l = l;
            }
        } else {
            let wg = pw.comp_wgate.unwrap();
            db.exec_mxfp8(&mut b.tbl, 2, b.hid.phy, wg, b.kv.phy)?;
            b.kv.inval_fast(b_exec * hd * 2)?;
            let cn = cw.comp_norm.as_ref().unwrap();
            let g_raw = b.kv.as_u16_mut(b_exec * hd);
            let mut snaps = mtp_pool_snaps;
            for r in 0..n {
                let sid = reqs[r].slot_id as usize;
                latents[r] = slots[sid].pool_comp_latent(
                    l,
                    reqs[r].pos as usize,
                    ratio,
                    hd,
                    eps,
                    &ckv_all[r],
                    &g_raw[r * hd..(r + 1) * hd],
                    cn,
                );
                if same_slot_causal
                    && let Some(ref mut ps) = snaps
                    && r < ps.len()
                {
                    ps[r] = slots[sid].snapshot_pools();
                }
            }
        }
    }
    if pw.idx_wq.is_some() {
        let (id, ih) = (cfg.index_head_dim, cfg.index_n_heads);
        let par_slots = n > 1 && !same_slot_causal;
        if let (Some(wk), Some(kn)) = (&cw.idx_wk, &cw.idx_kn) {
            if par_slots {
                let slots_ptr = slots.as_mut_ptr() as usize;
                pool.parallel_n(n.min(8), |tid, nt| {
                    for r in (tid..n).step_by(nt) {
                        let Some(ref lat) = latents[r] else { continue };
                        let sid = reqs[r].slot_id as usize;
                        unsafe {
                            (*((slots_ptr as *mut super::weights::KvCaches).add(sid))).push_idx_k(
                                None,
                                l,
                                reqs[r].pos as usize,
                                ratio,
                                hd,
                                id,
                                rd,
                                eps,
                                lat,
                                wk,
                                kn,
                                yarn_rope,
                            );
                        }
                    }
                });
            } else {
                for r in 0..n {
                    let Some(ref lat) = latents[r] else { continue };
                    let sid = reqs[r].slot_id as usize;
                    slots[sid].push_idx_k(
                        Some(pool),
                        l,
                        reqs[r].pos as usize,
                        ratio,
                        hd,
                        id,
                        rd,
                        eps,
                        lat,
                        wk,
                        kn,
                        yarn_rope,
                    );
                }
            }
        }
        if idx_ran {
            b.idxq.inval_fast(b_exec * ih * id * 2)?;
            b.hid.inval_fast(b_exec * DS41_HIDDEN * 2)?;
            let hid_u16 = b.hid.as_u16_mut(b_exec * DS41_HIDDEN);
            let iq_raw = b.idxq.as_u16_mut(b_exec * ih * id);
            let wp = cw.idx_wp.as_ref().unwrap();
            if same_slot_causal {
                topk_rows.resize(n, Vec::new());
            }
            if par_slots {
                let slots_ptr = slots.as_mut_ptr() as usize;
                let hid_ptr = hid_u16.as_ptr() as usize;
                let iq_ptr = iq_raw.as_ptr() as usize;
                pool.parallel_n(n.min(12), |tid, nt| {
                    let mut x_f = vec![0.0f32; DS41_HIDDEN];
                    for r in (tid..n).step_by(nt) {
                        unsafe {
                            let h_sl = std::slice::from_raw_parts(
                                (hid_ptr as *const u16).add(r * DS41_HIDDEN),
                                DS41_HIDDEN,
                            );
                            let q_sl = std::slice::from_raw_parts(
                                (iq_ptr as *const u16).add(r * ih * id),
                                ih * id,
                            );
                            bf16_to_f32_slice(h_sl, &mut x_f);
                            let sid = reqs[r].slot_id as usize;
                            (*((slots_ptr as *mut super::weights::KvCaches).add(sid)))
                                .select_sparse_topk(
                                    None,
                                    cfg,
                                    l,
                                    reqs[r].pos as usize,
                                    ratio,
                                    q_sl,
                                    &x_f,
                                    wp,
                                    yarn_rope,
                                );
                        }
                    }
                });
            } else {
                let mut x_f = vec![0.0f32; DS41_HIDDEN];
                for r in 0..n {
                    bf16_to_f32_slice(&hid_u16[r * DS41_HIDDEN..(r + 1) * DS41_HIDDEN], &mut x_f);
                    let sid = reqs[r].slot_id as usize;
                    slots[sid].select_sparse_topk(
                        Some(pool),
                        cfg,
                        l,
                        reqs[r].pos as usize,
                        ratio,
                        &iq_raw[r * ih * id..(r + 1) * ih * id],
                        &x_f,
                        wp,
                        yarn_rope,
                    );
                    if same_slot_causal {
                        topk_rows[r] = slots[sid].shared_topk.clone();
                    }
                }
            }
        } else {
            for req in reqs {
                slots[req.slot_id as usize].shared_topk.clear();
            }
        }
    }
    let total_el = cfg.kv_source_layers.len().max(1) * max_seq_pad * hd;
    if n > 1 && !same_slot_causal && latents.iter().any(Option::is_some) {
        let kv_ptr = kv_cmm.as_mut_ptr() as usize;
        let lat_ptr = latents.as_mut_ptr() as usize;
        pool.parallel_n(n.min(12), |tid, nt| {
            for r in (tid..n).step_by(nt) {
                unsafe {
                    if let Some(ref mut lat) = *(lat_ptr as *mut Option<Vec<f32>>).add(r) {
                        let sid = reqs[r].slot_id as usize;
                        let pos = reqs[r].pos as usize;
                        let (lcos, lsin) = yarn_rope.slice(pos + 1 - ratio);
                        apply_rope_interleaved(&mut lat[hd - rd..hd], lcos, lsin, false);
                        quant_fp4_act(lat, 16, true);
                        let row_off = (kv_src_idx[l] * max_seq_pad + pos / ratio) * hd;
                        let kc = &mut *(kv_ptr as *mut KvCmmSlot).add(sid);
                        let dst = &mut kc.comp_kv.as_u16_mut(total_el)[row_off..row_off + hd];
                        f32_to_bf16_slice(lat, dst);
                        let _ = kc.comp_kv.flush_slice_fast(row_off * 2, hd * 2);
                    }
                }
            }
        });
    } else {
        for (r, lat_opt) in latents.into_iter().enumerate() {
            if let Some(mut lat) = lat_opt {
                let sid = reqs[r].slot_id as usize;
                let pos = reqs[r].pos as usize;
                let (lcos, lsin) = yarn_rope.slice(pos + 1 - ratio);
                apply_rope_interleaved(&mut lat[hd - rd..hd], lcos, lsin, false);
                quant_fp4_act(&mut lat, 16, true);
                let row_off = (kv_src_idx[l] * max_seq_pad + pos / ratio) * hd;
                let dst = &mut kv_cmm[sid].comp_kv.as_u16_mut(total_el)[row_off..row_off + hd];
                f32_to_bf16_slice(&lat, dst);
                kv_cmm[sid].comp_kv.flush_slice_fast(row_off * 2, hd * 2)?;
            }
        }
    }
    prof.comp_idx += t_ci.elapsed().as_secs_f64() * 1e3;
    Ok(topk_rows)
}
