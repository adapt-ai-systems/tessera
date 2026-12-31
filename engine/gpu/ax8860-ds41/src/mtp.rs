//! TP=4 sliced-expert NVFP4 loader and 3-layer DSpark MTP helpers.

use crate::nvfp4_st::StDir;

/// Slice width along `moe_inter_dim` (`2304 = 18 * 128`).
pub(crate) const TP4_EXP_SLICE: usize = 128;

/// Returns `(exp_lo, exp_hi)` TP=4 slice counts for a batch tier.
pub fn tier_exp_slices(batch: usize) -> (usize, usize) {
    match batch {
        1 => (32, 36),
        2 => (48, 64),
        4 => (64, 116),
        8 => (128, 192),
        16 => (128, 288),
        _ => (64, 128),
    }
}

/// Returns OCM program budget in KiB for a batch tier.
pub(crate) fn tier_prog_kb(batch: usize) -> usize {
    match batch {
        16 => 2624,
        8 => 2304,
        _ => 1920,
    }
}

/// Returns `exp_joined` parameter for `split_experts_nvfp4`.
pub(crate) fn tier_exp_joined(_batch: usize) -> usize {
    40
}

#[cfg(feature = "ax8860")]
pub(crate) fn tier_def_strings(b: usize, elo: usize, ehi: usize) -> [String; 5] {
    [
        format!("batch={b}"),
        format!("exp_lo={elo}"),
        format!("exp_hi={ehi}"),
        format!("prog_kb={}", tier_prog_kb(b)),
        format!("exp_joined={}", tier_exp_joined(b)),
    ]
}

#[cfg(feature = "ax8860")]
pub(crate) fn batch_tiers(max_batch: usize, mtp: bool) -> Vec<usize> {
    use super::doorbell::{
        DS41_B1_BATCH, DS41_B2_BATCH, DS41_B4_BATCH, DS41_B8_BATCH, DS41_B16_BATCH,
    };
    let mut b = vec![DS41_B1_BATCH];
    if max_batch >= 2 {
        b.push(DS41_B2_BATCH);
    }
    if max_batch >= 3 {
        b.push(DS41_B4_BATCH);
    }
    if mtp {
        b.push(6);
    }
    if max_batch >= 7 || (!mtp && max_batch >= 5) {
        b.push(DS41_B8_BATCH);
    }
    if max_batch >= 9 {
        b.push(DS41_B16_BATCH);
    }
    b
}
/// Byte offsets inside one contiguous `split_experts_nvfp4` slice (`hidden = 5120`).
pub(crate) const OFF_SLICE_GU_W: usize = 0;
pub(crate) const OFF_SLICE_GU_S: usize = 256 * (5120 / 2); // 655_360
pub(crate) const OFF_SLICE_DN_W: usize = OFF_SLICE_GU_S + 256 * (5120 / 16); // 737_280
pub(crate) const OFF_SLICE_DN_S: usize = OFF_SLICE_DN_W + 5120 * (128 / 2); // 1_064_960
pub(crate) const SPLIT_SLICE_BYTES: usize = OFF_SLICE_DN_S + 5120 * (128 / 16); // 1_105_920

/// Returns `128`-channel slice indices owned by `rank` for `expert_id`.
pub(crate) fn tp4_expert_slices(
    expert_id: usize,
    rank: usize,
    world: usize,
    inner: usize,
) -> Vec<usize> {
    let n_slices = inner / TP4_EXP_SLICE;
    let mut out = Vec::with_capacity(n_slices.div_ceil(world));
    for s in 0..n_slices {
        if (s + expert_id) % world == rank {
            out.push(s);
        }
    }
    out
}

/// Returns `(start_slice_idx, n_slices)` for `expert_id` on `rank` across `n_experts` experts.
pub(crate) fn tp4_expert_slice_range(
    expert_id: usize,
    rank: usize,
    world: usize,
    inner: usize,
) -> (usize, usize) {
    let n_slices = inner / TP4_EXP_SLICE;
    let mut off = 0usize;
    for e in 0..expert_id {
        for s in 0..n_slices {
            if (s + e) % world == rank {
                off += 1;
            }
        }
    }
    let mut cnt = 0usize;
    for s in 0..n_slices {
        if (s + expert_id) % world == rank {
            cnt += 1;
        }
    }
    (off, cnt)
}

/// Total TP=4 slices owned by `rank` across `n_experts`.
pub(crate) fn tp4_total_slices(n_experts: usize, rank: usize, world: usize, inner: usize) -> usize {
    tp4_expert_slice_range(n_experts, rank, world, inner).0
}

/// Reorders FP8 NVFP4 scales into `split_experts_nvfp4` layout.
pub(crate) fn order_nvfp4_scales(src: &[u8], outputs: usize, groups: usize, dst: &mut [u8]) {
    let n_tiles = outputs / 128;
    let n_pairs = groups / 2;
    for t in 0..n_tiles {
        for o in 0..128 {
            let row = &src[(t * 128 + o) * groups..(t * 128 + o + 1) * groups];
            for p in 0..n_pairs {
                let di = ((t * n_pairs + p) * 128 + o) * 2;
                dst[di] = row[2 * p];
                dst[di + 1] = row[2 * p + 1];
            }
        }
    }
}

/// Packs one expert's TP=4 slices into contiguous `SPLIT_SLICE_BYTES` chunks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_split_expert_slices(
    st: &StDir,
    w1_stem: &str,
    w3_stem: &str,
    w2_stem: &str,
    expert_id: usize,
    rank: usize,
    world: usize,
    hidden: usize,
    inner: usize,
    dst: &mut [u8],
) -> Result<(usize, f32, f32, f32), String> {
    let loaded = load_tp4_expert_slices(
        st, w1_stem, w3_stem, w2_stem, expert_id, rank, world, hidden, inner,
    )?;
    let ns = loaded.slices.len();
    let w13_w = TP4_EXP_SLICE * (hidden / 2);
    let w13_s = TP4_EXP_SLICE * (hidden / 16);
    let w2_w = hidden * (TP4_EXP_SLICE / 2);
    let w2_s = hidden * (TP4_EXP_SLICE / 16);
    let sl_bytes = 2 * w13_w + 2 * w13_s + w2_w + w2_s;
    if dst.len() < ns * sl_bytes {
        return Err(format!(
            "split expert dst {} < {}",
            dst.len(),
            ns * sl_bytes
        ));
    }
    let mut gu_s_raw = vec![0u8; 2 * w13_s];
    for i in 0..ns {
        let base = i * sl_bytes;
        // gate_up[256, hidden/2] = 128 rows w1 then 128 rows w3.
        dst[base..base + w13_w].copy_from_slice(&loaded.w1[i * w13_w..(i + 1) * w13_w]);
        dst[base + w13_w..base + 2 * w13_w].copy_from_slice(&loaded.w3[i * w13_w..(i + 1) * w13_w]);
        // gate_up_scales[2, hidden/32, 128, 2]
        gu_s_raw[..w13_s].copy_from_slice(&loaded.s1[i * w13_s..(i + 1) * w13_s]);
        gu_s_raw[w13_s..].copy_from_slice(&loaded.s3[i * w13_s..(i + 1) * w13_s]);
        let off_gus = base + 2 * w13_w;
        order_nvfp4_scales(
            &gu_s_raw,
            256,
            hidden / 16,
            &mut dst[off_gus..off_gus + 2 * w13_s],
        );
        // down[hidden, 64]
        let off_dnw = off_gus + 2 * w13_s;
        dst[off_dnw..off_dnw + w2_w].copy_from_slice(&loaded.w2[i * w2_w..(i + 1) * w2_w]);
        // down_scales[hidden/128, 4, 128, 2]
        let off_dns = off_dnw + w2_w;
        order_nvfp4_scales(
            &loaded.s2[i * w2_s..(i + 1) * w2_s],
            hidden,
            TP4_EXP_SLICE / 16,
            &mut dst[off_dns..off_dns + w2_s],
        );
    }
    Ok((ns, loaded.gs1, loaded.gs3, loaded.gs2))
}

/// Packed TP=4 NVFP4 slices for one expert.
pub(crate) struct Tp4ExpertSlices {
    pub slices: Vec<usize>,
    pub w1: Vec<u8>,
    pub s1: Vec<u8>,
    pub gs1: f32,
    pub w3: Vec<u8>,
    pub s3: Vec<u8>,
    pub gs3: f32,
    pub w2: Vec<u8>,
    pub s2: Vec<u8>,
    pub gs2: f32,
}

/// Loads one expert's TP=4 inner slices from safetensors.
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_tp4_expert_slices(
    st: &StDir,
    w1_stem: &str,
    w3_stem: &str,
    w2_stem: &str,
    expert_id: usize,
    rank: usize,
    world: usize,
    hidden: usize,
    inner: usize,
) -> Result<Tp4ExpertSlices, String> {
    let slices = tp4_expert_slices(expert_id, rank, world, inner);
    let ns = slices.len();
    let w13_sl_w = TP4_EXP_SLICE * (hidden / 2);
    let w13_sl_s = TP4_EXP_SLICE * (hidden.next_multiple_of(512) / 16);
    let w2_sl_w = hidden * (TP4_EXP_SLICE / 2);
    let w2_sl_s = hidden * (TP4_EXP_SLICE / 16);

    let mut w1 = vec![0u8; ns * w13_sl_w];
    let mut s1 = vec![0u8; ns * w13_sl_s];
    let mut w3 = vec![0u8; ns * w13_sl_w];
    let mut s3 = vec![0u8; ns * w13_sl_s];
    let mut w2 = vec![0u8; ns * w2_sl_w];
    let mut s2 = vec![0u8; ns * w2_sl_s];

    // Slice ModelOpt NVFP4 directly, or pack full fallback tensor.
    let w13_is_nvfp4 = st.has(&format!("{w1_stem}.weight_scale"));
    let w2_is_nvfp4 = st.has(&format!("{w2_stem}.weight_scale"));
    let (mut gs1, mut gs3) = (1.0f32, 1.0f32);
    let (mut w1_all, mut s1_all, mut w3_all, mut s3_all) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let w13_row_w = hidden / 2;
    let w13_row_s = hidden.next_multiple_of(512) / 16;
    if !w13_is_nvfp4 {
        w1_all.resize(inner * w13_row_w, 0);
        s1_all.resize(inner * w13_row_s, 0);
        w3_all.resize(inner * w13_row_w, 0);
        s3_all.resize(inner * w13_row_s, 0);
        gs1 = st.load_nvfp4(
            w1_stem,
            0,
            inner,
            0,
            hidden,
            inner,
            hidden,
            &mut w1_all,
            &mut s1_all,
        )?;
        gs3 = st.load_nvfp4(
            w3_stem,
            0,
            inner,
            0,
            hidden,
            inner,
            hidden,
            &mut w3_all,
            &mut s3_all,
        )?;
    }
    let (mut w2_all, mut s2_all) = (Vec::new(), Vec::new());
    let w2_full_w_stride = inner / 2;
    let w2_full_s_stride = if w2_is_nvfp4 {
        inner / 16
    } else {
        inner.next_multiple_of(512) / 16
    };
    let gs2 = if w2_is_nvfp4 {
        // Read `w2` weight and scale in two contiguous reads.
        let (_, rw) = st.read_raw(&format!("{w2_stem}.weight"))?;
        let (_, rs) = st.read_raw(&format!("{w2_stem}.weight_scale"))?;
        w2_all = rw;
        s2_all = rs;
        let gs_key = format!("{w2_stem}.weight_scale_2");
        if st.has(&gs_key) {
            st.read_f32(&gs_key, 0, 0)?[0]
        } else {
            1.0
        }
    } else {
        w2_all.resize(hidden * w2_full_w_stride, 0);
        s2_all.resize(hidden * w2_full_s_stride, 0);
        st.load_nvfp4(
            w2_stem,
            0,
            hidden,
            0,
            inner,
            hidden,
            inner,
            &mut w2_all,
            &mut s2_all,
        )?
    };

    for (i, &sl) in slices.iter().enumerate() {
        let r0 = sl * TP4_EXP_SLICE;
        let r1 = r0 + TP4_EXP_SLICE;
        if w13_is_nvfp4 {
            gs1 = st.load_nvfp4(
                w1_stem,
                r0,
                r1,
                0,
                hidden,
                TP4_EXP_SLICE,
                hidden,
                &mut w1[i * w13_sl_w..(i + 1) * w13_sl_w],
                &mut s1[i * w13_sl_s..(i + 1) * w13_sl_s],
            )?;
            gs3 = st.load_nvfp4(
                w3_stem,
                r0,
                r1,
                0,
                hidden,
                TP4_EXP_SLICE,
                hidden,
                &mut w3[i * w13_sl_w..(i + 1) * w13_sl_w],
                &mut s3[i * w13_sl_s..(i + 1) * w13_sl_s],
            )?;
        } else {
            w1[i * w13_sl_w..(i + 1) * w13_sl_w]
                .copy_from_slice(&w1_all[r0 * w13_row_w..r1 * w13_row_w]);
            s1[i * w13_sl_s..(i + 1) * w13_sl_s]
                .copy_from_slice(&s1_all[r0 * w13_row_s..r1 * w13_row_s]);
            w3[i * w13_sl_w..(i + 1) * w13_sl_w]
                .copy_from_slice(&w3_all[r0 * w13_row_w..r1 * w13_row_w]);
            s3[i * w13_sl_s..(i + 1) * w13_sl_s]
                .copy_from_slice(&s3_all[r0 * w13_row_s..r1 * w13_row_s]);
        }
        let dst_w = &mut w2[i * w2_sl_w..(i + 1) * w2_sl_w];
        let dst_s = &mut s2[i * w2_sl_s..(i + 1) * w2_sl_s];
        let c_w0 = sl * (TP4_EXP_SLICE / 2);
        let c_s0 = sl * (TP4_EXP_SLICE / 16);
        for r in 0..hidden {
            let sw = &w2_all[r * w2_full_w_stride + c_w0..r * w2_full_w_stride + c_w0 + 64];
            dst_w[r * 64..(r + 1) * 64].copy_from_slice(sw);
            let ss = &s2_all[r * w2_full_s_stride + c_s0..r * w2_full_s_stride + c_s0 + 8];
            dst_s[r * 8..(r + 1) * 8].copy_from_slice(ss);
        }
    }

    Ok(Tp4ExpertSlices {
        slices,
        w1,
        s1,
        gs1,
        w3,
        s3,
        gs3,
        w2,
        s2,
        gs2,
    })
}

/// One active TP=4 expert slice scheduled on this chip.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitSliceJob {
    pub slice_idx: usize,
    pub s_gate: f32,
    pub s_up: f32,
    pub factors: [f32; 16],
}

/// Deterministic 4-chip routing plan for `split_experts_nvfp4`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_split_expert_plan(
    pool: Option<&tessera_ax8860::qwen4::pool::ThreadPool>,
    logits_raw: &[u16],
    gate_bias: &[f32],
    cfg: &super::weights::Ds41Config,
    reqs: &[super::turbo_proto::SlotStepReq],
    guard_ex: &[usize],
    rank: usize,
    world: usize,
    slice_ranges: &[(usize, usize)],
    s_gate: &[f32],
    s_up: &[f32],
    s_down: &[f32],
) -> (usize, Vec<SplitSliceJob>) {
    use super::doorbell::DS41_KV_DIM;
    use super::fast_cpu::route_gate_bf16;
    let n = reqs.len();
    let mut row_picks = [([0usize; 16], [0.0f32; 16], 0usize); 16];
    if n > 1
        && let Some(p) = pool
    {
        let rp_ptr = row_picks.as_mut_ptr() as usize;
        p.parallel_n(n.min(12), |tid, nt| {
            for b in (tid..n).step_by(nt) {
                let row_l = &logits_raw[b * DS41_KV_DIM..b * DS41_KV_DIM + cfg.n_routed_experts];
                let res = route_gate_bf16(
                    row_l,
                    gate_bias,
                    cfg.n_routed_experts,
                    cfg.n_activated_experts,
                    cfg.gate_temp,
                    cfg.norm_topk_prob,
                    cfg.route_scale,
                    guard_ex,
                    reqs[b].is_bos,
                );
                unsafe { *(rp_ptr as *mut ([usize; 16], [f32; 16], usize)).add(b) = res };
            }
        });
    } else {
        for (b, req) in reqs.iter().enumerate() {
            let row_l = &logits_raw[b * DS41_KV_DIM..b * DS41_KV_DIM + cfg.n_routed_experts];
            row_picks[b] = route_gate_bf16(
                row_l,
                gate_bias,
                cfg.n_routed_experts,
                cfg.n_activated_experts,
                cfg.gate_temp,
                cfg.norm_topk_prob,
                cfg.route_scale,
                guard_ex,
                req.is_bos,
            );
        }
    }
    let mut active = [(0usize, [0.0f32; 16]); 128];
    let mut n_act = 0usize;
    for b in 0..n {
        let (top_ids, top_wts, k_act) = row_picks[b];
        for k in 0..k_act {
            let eid = top_ids[k];
            if let Some((_, wts)) = active[..n_act].iter_mut().find(|(e, _)| *e == eid) {
                wts[b] += top_wts[k];
            } else {
                let mut wts = [0.0f32; 16];
                wts[b] = top_wts[k];
                active[n_act] = (eid, wts);
                n_act += 1;
            }
        }
    }
    // Append shared expert with unit weight on active rows.
    let mut sh_wts = [0.0f32; 16];
    sh_wts[..n].fill(1.0);
    active[n_act] = (cfg.n_routed_experts, sh_wts);
    n_act += 1;
    let act_sl = &mut active[..n_act];
    act_sl.sort_unstable_by_key(|&(e, _)| e);

    // Compute max slice count across ranks for C2C agreement.
    let n_inner_slices = cfg.moe_inter_dim / TP4_EXP_SLICE;
    let mut per_rank = [0usize; 8];
    for &(e, _) in act_sl.iter() {
        for (r, cnt) in per_rank.iter_mut().enumerate().take(world) {
            let base = n_inner_slices / world;
            let rem = n_inner_slices % world;
            let first = (r + world - (e % world)) % world;
            *cnt += base + usize::from(first < rem);
        }
    }
    let max_chip_slices = per_rank[..world].iter().copied().max().unwrap_or(0);

    let mut jobs = Vec::with_capacity(per_rank[rank]);
    for &(e, wts) in act_sl.iter() {
        let (off, cnt) = slice_ranges[e];
        let (sg, su, sd) = (s_gate[e], s_up[e], s_down[e]);
        let mut fac = [0.0f32; 16];
        for b in 0..n {
            fac[b] = wts[b] * sd;
        }
        for k in 0..cnt {
            jobs.push(SplitSliceJob {
                slice_idx: off + k,
                s_gate: sg,
                s_up: su,
                factors: fac,
            });
        }
    }
    (max_chip_slices, jobs)
}

/// Host-side DSpark Markov embedding table (`mtp.2.markov_head.embed`).
pub(crate) struct DsparkHeads {
    pub markov_embed: Vec<u16>,
}

impl DsparkHeads {
    pub fn load(st: &StDir, vocab_size: usize, _markov_rank: usize) -> Result<Self, String> {
        let markov_embed = st.read_bf16("mtp.2.markov_head.embed.weight", 0, vocab_size)?;
        Ok(Self { markov_embed })
    }
}

/// Lossless greedy verifier for DSpark draft block.
pub(crate) fn dspark_verify_greedy(drafts: &[u32], target_preds: &[u32]) -> (usize, Vec<u32>, u32) {
    debug_assert_eq!(target_preds.len(), drafts.len() + 1);
    let mut emitted = Vec::with_capacity(drafts.len() + 1);
    let mut accepted = 0usize;
    for (i, &d) in drafts.iter().enumerate() {
        let p = target_preds[i];
        emitted.push(p);
        if p == d {
            accepted += 1;
        } else {
            return (accepted, emitted, p);
        }
    }
    let bonus = target_preds[drafts.len()];
    emitted.push(bonus);
    (accepted, emitted, bonus)
}

/// Loaded per-rank 3-layer DSpark MTP manifest and CPU norms.
pub(crate) struct LoadedMtp {
    pub(crate) manifest: super::turbo_proto::PhyMtpManifest,
    pub(crate) cpu_layers: Vec<super::turbo_proto::CpuLayer>,
    pub(crate) main_norm: Vec<f32>,
    pub(crate) final_norm: Vec<f32>,
}

/// Per-expert `(s_gate, s_up, s_down)` scale tables returned by `pack_layer_experts_parallel`.
pub(crate) type ExpertScaleTables = (Vec<f32>, Vec<f32>, Vec<f32>);

/// Packs one layer's routed and shared experts in parallel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_layer_experts_parallel(
    st: &StDir,
    prefix: &str,
    n_routed: usize,
    rank: usize,
    world: usize,
    hidden: usize,
    inner: usize,
    host_exp_slab: &mut [u8],
) -> Result<ExpertScaleTables, String> {
    let n_total = n_routed + 1;
    let ranges: Vec<(usize, usize)> = (0..n_total)
        .map(|e| tp4_expert_slice_range(e, rank, world, inner))
        .collect();
    let n_thr = 8usize.min(n_total);
    let chunk_e = n_total.div_ceil(n_thr);
    let (mut sg, mut su, mut sd) = (
        vec![0.0f32; n_total],
        vec![0.0f32; n_total],
        vec![0.0f32; n_total],
    );
    std::thread::scope(|sc| -> Result<(), String> {
        let mut handles = Vec::with_capacity(n_thr);
        let mut slab_rem = &mut host_exp_slab[..];
        for t in 0..n_thr {
            let e0 = t * chunk_e;
            let e1 = (e0 + chunk_e).min(n_total);
            if e0 >= e1 {
                break;
            }
            let sl_start = ranges[e0].0;
            let sl_end = ranges[e1 - 1].0 + ranges[e1 - 1].1;
            let (chunk_slab, rest) = slab_rem.split_at_mut((sl_end - sl_start) * SPLIT_SLICE_BYTES);
            slab_rem = rest;
            let ranges_ref = &ranges;
            handles.push(
                sc.spawn(move || -> Result<Vec<(usize, f32, f32, f32)>, String> {
                    let mut res = Vec::with_capacity(e1 - e0);
                    for (e, &(off, cnt)) in ranges_ref.iter().enumerate().take(e1).skip(e0) {
                        let (w1, w3, w2) = if e < n_routed {
                            let b = format!("{prefix}.ffn.experts.{e}");
                            (format!("{b}.w1"), format!("{b}.w3"), format!("{b}.w2"))
                        } else if st.has(&format!("{prefix}.mlp.shared_experts.gate_proj.weight")) {
                            (
                                format!("{prefix}.mlp.shared_experts.gate_proj"),
                                format!("{prefix}.mlp.shared_experts.up_proj"),
                                format!("{prefix}.mlp.shared_experts.down_proj"),
                            )
                        } else {
                            (
                                format!("{prefix}.ffn.shared_experts.w1"),
                                format!("{prefix}.ffn.shared_experts.w3"),
                                format!("{prefix}.ffn.shared_experts.w2"),
                            )
                        };
                        let rel = off - sl_start;
                        let dst = &mut chunk_slab
                            [rel * SPLIT_SLICE_BYTES..(rel + cnt) * SPLIT_SLICE_BYTES];
                        let (_, s1, s3, s2) = pack_split_expert_slices(
                            st, &w1, &w3, &w2, e, rank, world, hidden, inner, dst,
                        )?;
                        res.push((e, s1, s3, s2));
                    }
                    Ok(res)
                }),
            );
        }
        for h in handles {
            for (e, s1, s3, s2) in h.join().map_err(|_| "expert pack thread panicked")?? {
                sg[e] = s1;
                su[e] = s3;
                sd[e] = s2;
            }
        }
        Ok(())
    })?;
    Ok((sg, su, sd))
}

/// Loads 3-layer DSpark MTP weights into CMM slabs.
pub(crate) fn load_mtp_for_rank(
    ctx: &crate::axcl_rt::AxclDeviceCtx,
    st: &StDir,
    cfg: &super::weights::Ds41Config,
    rank: usize,
    world: usize,
    slabs: &mut Vec<crate::axcl_rt::AxclDevBuf>,
) -> Result<LoadedMtp, String> {
    use super::doorbell::{
        DS41_HIDDEN, DS41_INNER_RAW, DS41_KV_DIM, DS41_O_GRP_IN, DS41_O_TP4_IN, DS41_Q_RANK_RAW,
        DS41_Q_TP4, DS41_VOCAB_CHUNK, DS41_VOCAB_CHUNKS, DS41_VOCAB_TP4_RAW,
    };
    use super::turbo_host::{SlabPacker, rel_mxfp8, rel_proj};
    use super::turbo_proto::{CpuLayer, PhyLayer, PhyMtpManifest, PhyProj};

    let n_mtp = cfg.n_mtp_layers;
    let n_routed = cfg.dspark_n_routed_experts;
    let n_total_exp = n_routed + 1;
    let n_local_heads = cfg.n_heads / world;
    let total_slices = tp4_total_slices(n_total_exp, rank, world, DS41_INNER_RAW);
    let mut host_exp = vec![0u8; total_slices * SPLIT_SLICE_BYTES];

    // Pack `main_proj` slices and `markov_head` chunks.
    let mut aux = SlabPacker::new(128 * 1024 * 1024);
    let mut mp_offs = [(0usize, 0usize); 3];
    for (k, slot) in mp_offs.iter_mut().enumerate() {
        *slot = aux.add_mxfp8(
            st,
            "mtp.0.main_proj",
            0,
            DS41_HIDDEN,
            k * DS41_HIDDEN,
            (k + 1) * DS41_HIDDEN,
            DS41_HIDDEN,
            DS41_HIDDEN,
        )?;
    }
    let v_base = rank * DS41_VOCAB_TP4_RAW;
    let mut mh_offs = Vec::with_capacity(DS41_VOCAB_CHUNKS);
    for ch in 0..DS41_VOCAB_CHUNKS {
        let r0 = v_base + ch * DS41_VOCAB_CHUNK;
        let r1 = (r0 + DS41_VOCAB_CHUNK).min(v_base + DS41_VOCAB_TP4_RAW);
        mh_offs.push(aux.add_mxfp8(
            st,
            "mtp.2.markov_head.head",
            r0,
            r1,
            0,
            cfg.dspark_markov_rank,
            DS41_VOCAB_CHUNK,
            DS41_KV_DIM,
        )?);
    }
    let aux_slab = aux.upload(ctx)?;
    let ab = aux_slab.dev_pa;
    let main_proj = [
        rel_mxfp8(ab, mp_offs[0]),
        rel_mxfp8(ab, mp_offs[1]),
        rel_mxfp8(ab, mp_offs[2]),
    ];
    let markov_head: Vec<PhyProj> = mh_offs.into_iter().map(|o| rel_mxfp8(ab, o)).collect();
    slabs.push(aux_slab);

    let mut phy_layers = Vec::with_capacity(n_mtp);
    let mut cpu_layers = Vec::with_capacity(n_mtp);
    for m in 0..n_mtp {
        let p = format!("mtp.{m}");
        let mut pack = SlabPacker::new(96 * 1024 * 1024);
        let wq_a_o = pack.add_mxfp8(
            st,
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
            st,
            &format!("{p}.attn.wq_b"),
            q_r0,
            q_r0 + DS41_Q_TP4,
            0,
            DS41_Q_RANK_RAW,
            DS41_Q_TP4,
            DS41_Q_RANK_RAW,
        )?;
        let wkv_o = pack.add_mxfp8(
            st,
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
            st,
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
            st,
            &format!("{p}.attn.wo_b"),
            0,
            DS41_HIDDEN,
            ob_c0,
            ob_c0 + DS41_O_TP4_IN,
            DS41_HIDDEN,
            DS41_O_TP4_IN,
        )?;
        let hc_attn_o = pack.add_hc_bf16(st, &format!("{p}.hc_attn_fn"))?;
        let hc_ffn_o = pack.add_hc_bf16(st, &format!("{p}.hc_ffn_fn"))?;
        let gate_proj_o = pack.add_proj(
            st,
            &format!("{p}.ffn.gate"),
            0,
            n_routed,
            0,
            DS41_HIDDEN,
            DS41_KV_DIM,
            DS41_HIDDEN,
        )?;
        let proj_slab = pack.upload(ctx)?;
        let pb = proj_slab.dev_pa;
        slabs.push(proj_slab);

        let exp_slab = ctx.alloc_with_pa(total_slices * SPLIT_SLICE_BYTES, false)?;
        let (sg, su, sd) = pack_layer_experts_parallel(
            st,
            &p,
            n_routed,
            rank,
            world,
            DS41_HIDDEN,
            DS41_INNER_RAW,
            &mut host_exp,
        )?;
        ctx.h2d(&exp_slab, &host_exp)?;
        phy_layers.push(PhyLayer {
            wq_a: rel_mxfp8(pb, wq_a_o),
            wq_b: rel_mxfp8(pb, wq_b_o),
            wkv: rel_mxfp8(pb, wkv_o),
            wo_a: wo_a_o.into_iter().map(|o| rel_mxfp8(pb, o)).collect(),
            wo_b: rel_mxfp8(pb, wo_b_o),
            hc_attn_proj: rel_mxfp8(pb, hc_attn_o),
            hc_ffn_proj: rel_mxfp8(pb, hc_ffn_o),
            gate_proj: rel_proj(pb, gate_proj_o),
            exp_gu_w: exp_slab.dev_pa,
            exp_s_gate: sg,
            exp_s_up: su,
            exp_s_down: sd,
            ..Default::default()
        });
        slabs.push(exp_slab);

        let hc_as = st.read_f32(&format!("{p}.hc_attn_scale"), 0, 0)?;
        let hc_fs = st.read_f32(&format!("{p}.hc_ffn_scale"), 0, 0)?;
        let sink_all = st.read_f32(&format!("{p}.attn.attn_sink"), 0, 0)?;
        cpu_layers.push(CpuLayer {
            layer_idx: m as u32,
            hc_attn_base: st.read_f32(&format!("{p}.hc_attn_base"), 0, 0)?,
            hc_attn_scale: [hc_as[0], hc_as[1], hc_as[2]],
            hc_ffn_base: st.read_f32(&format!("{p}.hc_ffn_base"), 0, 0)?,
            hc_ffn_scale: [hc_fs[0], hc_fs[1], hc_fs[2]],
            attn_norm: st.read_f32(&format!("{p}.attn_norm.weight"), 0, 0)?,
            ffn_norm: st.read_f32(&format!("{p}.ffn_norm.weight"), 0, 0)?,
            q_norm: st.read_f32(&format!("{p}.attn.q_norm.weight"), 0, 0)?,
            kv_norm: st.read_f32(&format!("{p}.attn.kv_norm.weight"), 0, 0)?,
            attn_sink: sink_all[rank * n_local_heads..(rank + 1) * n_local_heads].to_vec(),
            gate_bias: st.read_f32(&format!("{p}.ffn.gate.bias"), 0, 0)?,
            ..Default::default()
        });
    }
    let main_norm = st.read_f32("mtp.0.main_norm.weight", 0, 0)?;
    let final_norm = st.read_f32("mtp.2.norm.weight", 0, 0)?;
    Ok(LoadedMtp {
        manifest: PhyMtpManifest {
            main_proj,
            layers: phy_layers,
            markov_head,
        },
        cpu_layers,
        main_norm,
        final_norm,
    })
}
