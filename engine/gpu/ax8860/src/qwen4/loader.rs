//! Per-layer GGUF to CMM weight and step-table loader.

use super::doorbell::{
    CmmBuf, GDN_OUT_ROWS, MAX_BATCH, PLE_OUT_ROWS, QSA_CONTEXT, QSA_OUT_ROWS, ROUTER_ROUTES,
    write_table,
};
use super::gguf::GgufFile;
use super::weights::{
    CmmExperts, GdnSlot, HcFused, LayerKind, LayerWeights, Qwen4Config, ResFullAttn, ResGdn,
    ResMixBlock, ResMixer, ResPle, ResProduct, ResScratch, SharedExpert, StepLayer,
};
use tessera_gpukit::ax8860::Context;

pub(crate) fn alloc_slice_cmm<T: Copy>(ctx: &Context, vals: &[T]) -> Result<CmmBuf, String> {
    let b = CmmBuf::alloc_cached(ctx, std::mem::size_of_val(vals))?;
    let dst = unsafe { std::slice::from_raw_parts_mut(b.vir as *mut T, vals.len()) };
    dst.copy_from_slice(vals);
    b.flush()?;
    Ok(b)
}

pub(crate) fn load_layer(
    ctx: &Context,
    gguf: &GgufFile,
    cfg: &Qwen4Config,
    sc: &ResScratch,
    i: usize,
    threads: usize,
) -> Result<(LayerWeights, StepLayer), String> {
    let (h, hc, hc_w) = (
        cfg.hidden_size,
        cfg.hc_count,
        cfg.hc_count * cfg.hidden_size,
    );
    let ple = if cfg.ple_layer_idx == Some(i) {
        let pk = gguf.tensor_bf16(&format!("blk.{i}.ple_key.weight"))?;
        let pv = gguf.tensor_bf16(&format!("blk.{i}.ple_value.weight"))?;
        let kv_proj = ResProduct::from_parts(
            ctx,
            &[(pk, hc_w), (pv, h)],
            cfg.ple_embed_dim,
            PLE_OUT_ROWS,
            sc.in_2048.phy,
            sc.out_10240.phy,
            threads,
        )?;
        Some(ResPle {
            kv_proj,
            conv: gguf.tensor_f32(&format!("blk.{i}.ple_conv1d.weight"))?,
            norm_key: gguf.tensor_f32(&format!("blk.{i}.ple_norm_key.weight"))?,
            norm_query: gguf.tensor_f32(&format!("blk.{i}.ple_norm_query.weight"))?,
            norm_conv: gguf.tensor_f32(&format!("blk.{i}.ple_norm_conv.weight"))?,
        })
    } else {
        None
    };

    let attn_hc = HcFused::from_gguf(
        ctx,
        gguf,
        &format!("blk.{i}.hc_attn_down.weight"),
        &format!("blk.{i}.hc_attn_up.weight"),
        hc,
        h,
        cfg.hc_lowrank,
        0,
        None,
        None,
        threads,
    )?;
    let attn_mix = ResMixBlock::new(
        ctx,
        gguf.tensor_f32(&format!("blk.{i}.hc_attn_norm.weight"))?,
        attn_hc,
        sc.in_8192.phy,
        sc.hc_y.phy,
        0,
        sc.hc_parts.phy,
    )?;
    let attn_inject = gguf
        .tensor_bf16(&format!("blk.{i}.hc_attn_inject.weight"))?
        .to_vec();

    let rt_f32 = gguf.tensor_f32(&format!("blk.{i}.ffn_gate_inp.weight"))?;
    let sh_sc = gguf.tensor_f32(&format!("blk.{i}.ffn_gate_inp_shexp.weight"))?;
    let mlp_hc = HcFused::from_gguf(
        ctx,
        gguf,
        &format!("blk.{i}.hc_ffn_down.weight"),
        &format!("blk.{i}.hc_ffn_up.weight"),
        hc,
        h,
        cfg.hc_lowrank,
        ROUTER_ROUTES,
        Some((&rt_f32, cfg.num_experts)),
        Some((&sh_sc, 1)),
        threads,
    )?;
    let mlp_mix = ResMixBlock::new(
        ctx,
        gguf.tensor_f32(&format!("blk.{i}.hc_ffn_norm.weight"))?,
        mlp_hc,
        sc.in_8192.phy,
        sc.hc_y.phy,
        sc.hc_scores.phy,
        sc.hc_parts.phy,
    )?;
    let mlp_inject = gguf
        .tensor_bf16(&format!("blk.{i}.hc_ffn_inject.weight"))?
        .to_vec();

    let mixer = match cfg.layer_types[i] {
        LayerKind::Linear => {
            let qkv = gguf.tensor_bf16(&format!("blk.{i}.attn_qkv.weight"))?;
            let gate = gguf.tensor_bf16(&format!("blk.{i}.attn_gate.weight"))?;
            let alpha = gguf.tensor_bf16(&format!("blk.{i}.ssm_alpha.weight"))?;
            let beta = gguf.tensor_bf16(&format!("blk.{i}.ssm_beta.weight"))?;
            let in_proj = ResProduct::from_parts(
                ctx,
                &[
                    (qkv, 8192),
                    (gate, 4096),
                    (alpha, cfg.lin_val_heads),
                    (beta, cfg.lin_val_heads),
                ],
                h,
                GDN_OUT_ROWS,
                sc.hc_y.phy,
                sc.out_12800.phy,
                threads,
            )?;
            let out_proj = ResProduct::from_parts(
                ctx,
                &[(gguf.tensor_bf16(&format!("blk.{i}.ssm_out.weight"))?, h)],
                4096,
                h,
                sc.in_4096.phy,
                sc.out_2048.phy,
                threads,
            )?;
            let raw_c = gguf.tensor_f32(&format!("blk.{i}.ssm_conv1d.weight"))?;
            let (taps, ch) = (cfg.lin_conv_k, raw_c.len() / cfg.lin_conv_k);
            let mut conv1d = vec![0.0f32; raw_c.len()];
            for c in 0..ch {
                for t in 0..taps {
                    conv1d[t * ch + c] = raw_c[c * taps + t];
                }
            }
            ResMixer::Linear(ResGdn {
                in_proj,
                out_proj,
                conv1d,
                dt_bias: gguf.tensor_f32(&format!("blk.{i}.ssm_dt.bias"))?,
                ssm_a: gguf.tensor_f32(&format!("blk.{i}.ssm_a"))?,
                norm: gguf.tensor_f32(&format!("blk.{i}.ssm_norm.weight"))?,
            })
        }
        LayerKind::Full => {
            let q = gguf.tensor_bf16(&format!("blk.{i}.attn_q.weight"))?;
            let k = gguf.tensor_bf16(&format!("blk.{i}.attn_k.weight"))?;
            let v = gguf.tensor_bf16(&format!("blk.{i}.attn_v.weight"))?;
            let iq = gguf.tensor_bf16(&format!("blk.{i}.indexer.q_proj.weight"))?;
            let ik = gguf.tensor_bf16(&format!("blk.{i}.indexer.k_proj.weight"))?;
            let in_proj = ResProduct::from_parts(
                ctx,
                &[
                    (q, cfg.num_heads * 2 * cfg.head_dim),
                    (k, cfg.num_kv_heads * cfg.head_dim),
                    (v, cfg.num_kv_heads * cfg.head_dim),
                    (iq, cfg.idx_heads * cfg.idx_head_dim),
                    (ik, cfg.idx_head_dim),
                ],
                h,
                QSA_OUT_ROWS,
                sc.hc_y.phy,
                sc.out_10240.phy,
                threads,
            )?;
            let out_proj = ResProduct::from_parts(
                ctx,
                &[(gguf.tensor_bf16(&format!("blk.{i}.attn_output.weight"))?, h)],
                cfg.num_heads * cfg.head_dim,
                h,
                sc.in_4096.phy,
                sc.out_2048.phy,
                threads,
            )?;
            ResMixer::Full(ResFullAttn {
                in_proj,
                out_proj,
                q_norm: gguf.tensor_f32(&format!("blk.{i}.attn_q_norm.weight"))?,
                k_norm: gguf.tensor_f32(&format!("blk.{i}.attn_k_norm.weight"))?,
                idx_q_norm: gguf.tensor_f32(&format!("blk.{i}.indexer.q_norm.weight"))?,
                idx_k_norm: gguf.tensor_f32(&format!("blk.{i}.indexer.k_norm.weight"))?,
            })
        }
    };

    let experts_gu = CmmExperts::from_gguf(
        ctx,
        gguf.tensor_bytes(&format!("blk.{i}.ffn_gate_up_exps.weight"))?,
        gguf.tensor_f32(&format!("blk.{i}.ffn_gate_up_exps.scale"))?,
        cfg.num_experts,
        2 * cfg.moe_ffn,
        h,
        threads,
    )?;
    let experts_dn = CmmExperts::from_gguf(
        ctx,
        gguf.tensor_bytes(&format!("blk.{i}.ffn_down_exps.weight"))?,
        gguf.tensor_f32(&format!("blk.{i}.ffn_down_exps.scale"))?,
        cfg.num_experts,
        h,
        cfg.moe_ffn,
        threads,
    )?;
    let shared_full = SharedExpert::from_bf16(
        ctx,
        gguf.tensor_bf16(&format!("blk.{i}.ffn_gate_shexp.weight"))?,
        gguf.tensor_bf16(&format!("blk.{i}.ffn_up_shexp.weight"))?,
        gguf.tensor_bf16(&format!("blk.{i}.ffn_down_shexp.weight"))?,
        h,
        cfg.shared_ffn,
        threads,
    )?;

    let step = build_step_layer(
        ctx,
        cfg,
        sc,
        i,
        ple.is_some(),
        &attn_mix,
        &attn_inject,
        &mlp_mix,
        &mlp_inject,
        &mixer,
    )?;
    let lw = LayerWeights {
        ple,
        attn_mix,
        attn_inject,
        mixer,
        mlp_mix,
        mlp_inject,
        experts_gu,
        experts_dn,
        shared_full,
    };
    Ok((lw, step))
}

#[allow(clippy::too_many_arguments)]
fn build_step_layer(
    ctx: &Context,
    cfg: &Qwen4Config,
    sc: &ResScratch,
    i: usize,
    has_ple: bool,
    attn_mix: &ResMixBlock,
    attn_inject: &[u16],
    mlp_mix: &ResMixBlock,
    mlp_inject: &[u16],
    mixer: &ResMixer,
) -> Result<StepLayer, String> {
    let attn_norm = alloc_slice_cmm(ctx, &attn_mix.norm)?;
    let attn_inj = alloc_slice_cmm(ctx, attn_inject)?;
    let mut attn_step = CmmBuf::alloc_cached(ctx, 128)?;
    let (pre_y, pre_g) = if i == 0 || has_ple {
        (sc.zeros_2048.phy, sc.gains_zero.phy)
    } else {
        (sc.moe_y.phy, sc.gains_b.phy)
    };
    let ab = attn_mix.hc.slab.phy;
    write_table(
        &mut attn_step,
        &[
            pre_y,
            pre_g,
            attn_norm.phy,
            attn_inj.phy,
            ab,
            ab + attn_mix.hc.off_down_w as u64,
            ab + attn_mix.hc.off_down_s as u64,
            ab + attn_mix.hc.off_up_w as u64,
            ab + attn_mix.hc.off_up_s as u64,
            sc.hyper_cmm.phy,
            sc.gains_a.phy,
            sc.hc_y.phy,
            sc.in_8192.phy,
            sc.gain_parts.phy,
            sc.hc_parts.phy,
        ],
    )?;

    let mlp_norm = alloc_slice_cmm(ctx, &mlp_mix.norm)?;
    let mlp_inj = alloc_slice_cmm(ctx, mlp_inject)?;
    let mut mlp_step = CmmBuf::alloc_cached(ctx, 160)?;
    let mb = mlp_mix.hc.slab.phy;
    write_table(
        &mut mlp_step,
        &[
            sc.out_2048.phy,
            sc.gains_a.phy,
            mlp_norm.phy,
            mlp_inj.phy,
            mb,
            mb + mlp_mix.hc.off_down_w as u64,
            mb + mlp_mix.hc.off_down_s as u64,
            mb + mlp_mix.hc.off_up_w as u64,
            mb + mlp_mix.hc.off_up_s as u64,
            mb + mlp_mix.hc.off_rt_w as u64,
            mb + mlp_mix.hc.off_rt_s as u64,
            sc.hyper_cmm.phy,
            sc.gains_b.phy,
            sc.hc_y.phy,
            sc.hc_scores.phy,
            sc.in_8192.phy,
            sc.gain_parts.phy,
            sc.hc_parts.phy,
        ],
    )?;

    let (
        mut gdn_st,
        mut gdn_chist,
        mut gdn_cw,
        mut gdn_dt,
        mut gdn_sa,
        mut gdn_norm,
        mut gdn_slots,
    ) = (None, None, None, None, None, None, None);
    let (mut qsa_k, mut qsa_v, mut qsa_qn, mut qsa_table) = (None, None, None, None);

    match mixer {
        ResMixer::Linear(g) => {
            let mut st = CmmBuf::alloc_cached(
                ctx,
                cfg.lin_val_heads * cfg.lin_val_dim * cfg.lin_key_dim * 2,
            )?;
            st.as_mut_slice().fill(0);
            st.flush()?;
            let qkv_w =
                2 * cfg.lin_key_heads * cfg.lin_key_dim + cfg.lin_val_heads * cfg.lin_val_dim;
            let mut ch = CmmBuf::alloc_cached(ctx, (cfg.lin_conv_k - 1) * qkv_w * 2)?;
            ch.as_mut_slice().fill(0);
            ch.flush()?;
            let (cw, dt, sa, nm) = (
                alloc_slice_cmm(ctx, &g.conv1d)?,
                alloc_slice_cmm(ctx, &g.dt_bias)?,
                alloc_slice_cmm(ctx, &g.ssm_a)?,
                alloc_slice_cmm(ctx, &g.norm)?,
            );
            let mk_slot = || -> Result<GdnSlot, String> {
                let raw_cmm = CmmBuf::alloc_cached(ctx, MAX_BATCH * GDN_OUT_ROWS * 2)?;
                let kq_cmm = CmmBuf::alloc_cached(ctx, 16 * (2 * MAX_BATCH) * 128 * 2)?;
                let delta_cmm = CmmBuf::alloc_cached(ctx, 32 * MAX_BATCH * 128 * 4)?;
                let log2g_cmm = CmmBuf::alloc_cached(ctx, MAX_BATCH * 32 * 4)?;
                for b in [&raw_cmm, &kq_cmm, &delta_cmm, &log2g_cmm] {
                    b.invalidate()?;
                }
                let mut in_table = CmmBuf::alloc_cached(ctx, 64)?;
                write_table(
                    &mut in_table,
                    &[
                        sc.hc_y.phy,
                        g.in_proj.w.phy,
                        g.in_proj.scales.phy,
                        g.in_proj.factors.phy,
                        raw_cmm.phy,
                    ],
                )?;
                let mut conv_table = CmmBuf::alloc_cached(ctx, 64)?;
                write_table(
                    &mut conv_table,
                    &[raw_cmm.phy, ch.phy, cw.phy, kq_cmm.phy, sc.gdn_v.phy],
                )?;
                let mut state_table = CmmBuf::alloc_cached(ctx, 64)?;
                write_table(&mut state_table, &[kq_cmm.phy, st.phy, sc.sk_sq_out.phy])?;
                let mut solve_table = CmmBuf::alloc_cached(ctx, 128)?;
                write_table(
                    &mut solve_table,
                    &[
                        raw_cmm.phy,
                        kq_cmm.phy,
                        sc.gdn_v.phy,
                        sc.sk_sq_out.phy,
                        dt.phy,
                        sa.phy,
                        nm.phy,
                        delta_cmm.phy,
                        log2g_cmm.phy,
                        sc.in_4096.phy,
                    ],
                )?;
                Ok(GdnSlot {
                    raw_cmm,
                    kq_cmm,
                    delta_cmm,
                    log2g_cmm,
                    in_table,
                    conv_table,
                    state_table,
                    solve_table,
                })
            };
            gdn_slots = Some([mk_slot()?, mk_slot()?]);
            (gdn_st, gdn_chist, gdn_cw, gdn_dt, gdn_sa, gdn_norm) =
                (Some(st), Some(ch), Some(cw), Some(dt), Some(sa), Some(nm));
        }
        ResMixer::Full(fa) => {
            let mut kc = CmmBuf::alloc_cached(ctx, 2 * QSA_CONTEXT * cfg.head_dim * 2)?;
            let mut vc = CmmBuf::alloc_cached(ctx, 2 * QSA_CONTEXT * cfg.head_dim * 2)?;
            for b in [&mut kc, &mut vc] {
                b.as_mut_slice().fill(0);
                b.flush()?;
            }
            let qn = alloc_slice_cmm(ctx, &fa.q_norm)?;
            let mut tbl = CmmBuf::alloc_cached(ctx, 64)?;
            write_table(
                &mut tbl,
                &[
                    sc.out_10240.phy,
                    kc.phy,
                    vc.phy,
                    sc.qsa_vis.phy,
                    sc.qsa_cos.phy,
                    sc.qsa_sin.phy,
                    qn.phy,
                    sc.in_4096.phy,
                ],
            )?;
            (qsa_k, qsa_v, qsa_qn, qsa_table) = (Some(kc), Some(vc), Some(qn), Some(tbl));
        }
    }
    Ok(StepLayer {
        _attn_norm: attn_norm,
        _attn_inj: attn_inj,
        attn_step,
        _mlp_norm: mlp_norm,
        _mlp_inj: mlp_inj,
        mlp_step,
        gdn_st,
        gdn_chist,
        _gdn_cw: gdn_cw,
        _gdn_dt: gdn_dt,
        _gdn_sa: gdn_sa,
        _gdn_norm: gdn_norm,
        gdn_slots,
        qsa_k,
        qsa_v,
        _qsa_qn: qsa_qn,
        qsa_table,
    })
}
