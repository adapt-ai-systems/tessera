//! GLM-5.3 shard tensor slicing and NVFP4/FP8 packing.

use super::doorbell::{
    GLM53_DENSE_INNER_PAD, GLM53_DENSE_INNER_RAW, GLM53_EXPERTS, GLM53_HIDDEN, GLM53_KV_A_RAW,
    GLM53_LOCAL_HEADS, GLM53_MOE_INNER, GLM53_NOPE, GLM53_O_TP4_IN, GLM53_Q_LATENT, GLM53_Q_TP4,
    GLM53_V_HEAD_DIM, GLM53_VOCAB_CHUNK, GLM53_VOCAB_CHUNKS, GLM53_VOCAB_TP4_RAW,
};
use super::protocol::{CpuTensorKind, SlabKind};
use super::streamer::{
    PendingTensor, ShardSink, SingleShard, decode_to_bf16, decode_to_f32, dequant_fp8_full,
    is_needed_key, split_stem,
};
use super::weights::{GLM53_SHARED_SLOT, Glm53Config};
use std::collections::{BTreeMap, HashMap};
use tessera_ax8860::qwen4::gguf::{f32_to_bf16, fp8_to_f32, pack_f32_nvfp4};

pub(super) fn process_shard<S: ShardSink>(
    shard: &SingleShard,
    cfg: &Glm53Config,
    pending: &mut HashMap<String, PendingTensor>,
    sink: &mut S,
) -> Result<(), String> {
    let mut stems: BTreeMap<String, ()> = BTreeMap::new();
    for key in shard.entries.keys() {
        if !is_needed_key(key, cfg.n_layers) {
            continue;
        }
        if key == "model.embed_tokens.weight" {
            let (e, raw) = shard.read_all(key)?;
            let bf16 = decode_to_bf16(&e.dtype, &raw)?;
            sink.on_embed_tokens(bf16)?;
            continue;
        }
        if let Some((stem, _)) = split_stem(key) {
            stems.insert(stem.to_string(), ());
        }
    }
    for key in pending.keys() {
        if let Some((stem, _)) = split_stem(key) {
            stems.insert(stem.to_string(), ());
        }
    }

    for stem in stems.into_keys() {
        emit_stem(shard, &stem, cfg, pending, sink)?;
    }
    Ok(())
}

fn has_key(shard: &SingleShard, pending: &HashMap<String, PendingTensor>, key: &str) -> bool {
    shard.entries.contains_key(key) || pending.contains_key(key)
}

fn fetch_key(
    shard: &SingleShard,
    pending: &mut HashMap<String, PendingTensor>,
    key: &str,
) -> Result<(String, Vec<usize>, Vec<u8>), String> {
    if let Some(p) = pending.remove(key) {
        return Ok((p.dtype, p.shape, p.raw));
    }
    let (e, raw) = shard.read_all(key)?;
    Ok((e.dtype, e.shape, raw))
}

fn stash_if_in_shard(
    shard: &SingleShard,
    pending: &mut HashMap<String, PendingTensor>,
    key: &str,
) -> Result<(), String> {
    if shard.entries.contains_key(key) && !pending.contains_key(key) {
        let (e, raw) = shard.read_all(key)?;
        pending.insert(
            key.to_string(),
            PendingTensor {
                dtype: e.dtype,
                shape: e.shape,
                raw,
            },
        );
    }
    Ok(())
}

fn emit_stem<S: ShardSink>(
    shard: &SingleShard,
    stem: &str,
    cfg: &Glm53Config,
    pending: &mut HashMap<String, PendingTensor>,
    sink: &mut S,
) -> Result<(), String> {
    if stem == "model.norm" {
        let k = "model.norm.weight";
        if has_key(shard, pending, k) {
            let (dt, _, raw) = fetch_key(shard, pending, k)?;
            let v = decode_to_f32(&dt, &raw)?;
            for r in 0..4 {
                sink.on_cpu_f32(r, CpuTensorKind::FinalNorm, 0, &v)?;
            }
        }
        return Ok(());
    }
    if stem == "lm_head" {
        return emit_linear(shard, stem, LinearRole::LmHead, 0, 0, pending, sink);
    }

    let Some(rest) = stem.strip_prefix("model.layers.") else {
        return Ok(());
    };
    let Some((l_str, tail)) = rest.split_once('.') else {
        return Ok(());
    };
    let Ok(l) = l_str.parse::<usize>() else {
        return Ok(());
    };
    if l >= cfg.n_layers {
        return Ok(());
    }

    match tail {
        "input_layernorm" => emit_cpu_f32_bcast(
            shard,
            pending,
            &format!("{stem}.weight"),
            CpuTensorKind::InputNorm,
            l,
            sink,
        ),
        "post_attention_layernorm" => emit_cpu_f32_bcast(
            shard,
            pending,
            &format!("{stem}.weight"),
            CpuTensorKind::PostAttnNorm,
            l,
            sink,
        ),
        "self_attn.q_a_layernorm" => emit_cpu_f32_bcast(
            shard,
            pending,
            &format!("{stem}.weight"),
            CpuTensorKind::QNorm,
            l,
            sink,
        ),
        "self_attn.kv_a_layernorm" => emit_cpu_f32_bcast(
            shard,
            pending,
            &format!("{stem}.weight"),
            CpuTensorKind::KvNorm,
            l,
            sink,
        ),
        "self_attn.q_a_proj" => emit_linear(shard, stem, LinearRole::Qa, l, 0, pending, sink),
        "self_attn.kv_a_proj_with_mqa" => {
            emit_linear(shard, stem, LinearRole::Kva, l, 0, pending, sink)
        }
        "self_attn.q_b_proj" => emit_linear(shard, stem, LinearRole::Qb, l, 0, pending, sink),
        "self_attn.o_proj" => emit_linear(shard, stem, LinearRole::OProj, l, 0, pending, sink),
        "self_attn.kv_b_proj" => emit_kv_b(shard, stem, l, pending, sink),
        "self_attn.indexer.wq_b" => {
            emit_linear(shard, stem, LinearRole::IdxWq, l, 0, pending, sink)
        }
        "self_attn.indexer.wk" => emit_cpu_f32_bcast(
            shard,
            pending,
            &format!("{stem}.weight"),
            CpuTensorKind::IdxWk,
            l,
            sink,
        ),
        "self_attn.indexer.k_norm" => {
            emit_cpu_f32_bcast(
                shard,
                pending,
                &format!("{stem}.weight"),
                CpuTensorKind::IdxKNorm,
                l,
                sink,
            )?;
            emit_cpu_f32_bcast(
                shard,
                pending,
                &format!("{stem}.bias"),
                CpuTensorKind::IdxKBias,
                l,
                sink,
            )
        }
        "self_attn.indexer.weights_proj" => emit_cpu_f32_bcast(
            shard,
            pending,
            &format!("{stem}.weight"),
            CpuTensorKind::IdxWeights,
            l,
            sink,
        ),
        "mlp.gate" => emit_cpu_f32_bcast(
            shard,
            pending,
            &format!("{stem}.weight"),
            CpuTensorKind::RouterW,
            l,
            sink,
        ),
        "mlp.gate.e_score_correction_bias" => {
            emit_cpu_f32_bcast(shard, pending, stem, CpuTensorKind::RouterBias, l, sink)
        }
        "mlp.gate_proj" if l < cfg.dense_layers => {
            emit_linear(shard, stem, LinearRole::DenseGate, l, 0, pending, sink)
        }
        "mlp.up_proj" if l < cfg.dense_layers => {
            emit_linear(shard, stem, LinearRole::DenseUp, l, 0, pending, sink)
        }
        "mlp.down_proj" if l < cfg.dense_layers => {
            emit_linear(shard, stem, LinearRole::DenseDown, l, 0, pending, sink)
        }
        "mlp.shared_experts.gate_proj" => emit_linear(
            shard,
            stem,
            LinearRole::ExpertGate,
            l,
            GLM53_SHARED_SLOT,
            pending,
            sink,
        ),
        "mlp.shared_experts.up_proj" => emit_linear(
            shard,
            stem,
            LinearRole::ExpertUp,
            l,
            GLM53_SHARED_SLOT,
            pending,
            sink,
        ),
        "mlp.shared_experts.down_proj" => emit_linear(
            shard,
            stem,
            LinearRole::ExpertDown,
            l,
            GLM53_SHARED_SLOT,
            pending,
            sink,
        ),
        other => {
            if let Some(er) = other.strip_prefix("mlp.experts.")
                && let Some((e_str, proj)) = er.split_once('.')
                && let Ok(eid) = e_str.parse::<usize>()
                && eid < GLM53_EXPERTS
            {
                let role = match proj {
                    "gate_proj" => LinearRole::ExpertGate,
                    "up_proj" => LinearRole::ExpertUp,
                    "down_proj" => LinearRole::ExpertDown,
                    _ => return Ok(()),
                };
                return emit_linear(shard, stem, role, l, eid, pending, sink);
            }
            Ok(())
        }
    }
}

fn emit_cpu_f32_bcast<S: ShardSink>(
    shard: &SingleShard,
    pending: &mut HashMap<String, PendingTensor>,
    key: &str,
    kind: CpuTensorKind,
    layer: usize,
    sink: &mut S,
) -> Result<(), String> {
    if !has_key(shard, pending, key) {
        return Ok(());
    }
    let (dt, _, raw) = fetch_key(shard, pending, key)?;
    let vals = decode_to_f32(&dt, &raw)?;
    for r in 0..4 {
        sink.on_cpu_f32(r, kind, layer, &vals)?;
    }
    Ok(())
}

/// Decodes OCP FP4 E2M1 + FP8 E4M3FN + F32.
fn dequant_nvfp4_to_bf16(
    rows: usize,
    w_half_cols: usize,
    w_raw: &[u8],
    s_raw: &[u8],
    gs: f32,
) -> Vec<u16> {
    const FP4: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let cols = w_half_cols * 2;
    let s_cols = cols / 16;
    let mut out = vec![0u16; rows * cols];
    for r in 0..rows {
        let wr = &w_raw[r * w_half_cols..(r + 1) * w_half_cols];
        let sr = &s_raw[r * s_cols..(r + 1) * s_cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        for g in 0..s_cols {
            let sc = fp8_to_f32(sr[g]) * gs;
            for j in 0..8 {
                let b = wr[g * 8 + j];
                dst[g * 16 + 2 * j] = f32_to_bf16(FP4[(b & 0x0f) as usize] * sc);
                dst[g * 16 + 2 * j + 1] = f32_to_bf16(FP4[(b >> 4) as usize] * sc);
            }
        }
    }
    out
}

fn emit_kv_b<S: ShardSink>(
    shard: &SingleShard,
    stem: &str,
    layer: usize,
    pending: &mut HashMap<String, PendingTensor>,
    sink: &mut S,
) -> Result<(), String> {
    let w_key = format!("{stem}.weight");
    let ws_key = format!("{stem}.weight_scale");
    let ws2_key = format!("{stem}.weight_scale_2");
    let wg_key = format!("{stem}.weight_global_scale");
    if !has_key(shard, pending, &w_key) {
        for k in [
            &ws_key,
            &ws2_key,
            &wg_key,
            &format!("{stem}.weight_scale_inv"),
            &format!("{stem}.scale_inv"),
        ] {
            stash_if_in_shard(shard, pending, k)?;
        }
        return Ok(());
    }
    let w_dtype = shard
        .entries
        .get(&w_key)
        .map(|e| e.dtype.clone())
        .or_else(|| pending.get(&w_key).map(|p| p.dtype.clone()))
        .unwrap();

    if w_dtype == "U8" {
        if !has_key(shard, pending, &ws_key)
            || (!has_key(shard, pending, &ws2_key) && !has_key(shard, pending, &wg_key))
        {
            for k in [&w_key, &ws_key, &ws2_key, &wg_key] {
                stash_if_in_shard(shard, pending, k)?;
            }
            return Ok(());
        }
        let (_, shape, w_raw) = fetch_key(shard, pending, &w_key)?;
        let (_, _, s_raw) = fetch_key(shard, pending, &ws_key)?;
        let gs = if has_key(shard, pending, &ws2_key) {
            let (dt, _, raw) = fetch_key(shard, pending, &ws2_key)?;
            decode_to_f32(&dt, &raw)?[0]
        } else {
            let (dt, _, raw) = fetch_key(shard, pending, &wg_key)?;
            1.0 / decode_to_f32(&dt, &raw)?[0]
        };
        let rows = shape[0];
        let cols = shape[1] * 2;
        let full_bf16 = dequant_nvfp4_to_bf16(rows, shape[1], &w_raw, &s_raw, gs);
        let rows_per_rank = GLM53_LOCAL_HEADS * (GLM53_NOPE + GLM53_V_HEAD_DIM);
        for rank in 0..4 {
            let r0 = rank * rows_per_rank;
            let r1 = r0 + rows_per_rank;
            sink.on_cpu_bf16(
                rank,
                CpuTensorKind::KvB,
                layer,
                &full_bf16[r0 * cols..r1 * cols],
            )?;
        }
        return Ok(());
    }

    let is_fp8 = w_dtype == "F8_E4M3";
    let scale_key = if is_fp8 {
        find_scale_key(shard, pending, stem)
    } else {
        None
    };
    if is_fp8 && scale_key.is_none() {
        stash_if_in_shard(shard, pending, &w_key)?;
        return Ok(());
    }
    let (dt, shape, raw) = fetch_key(shard, pending, &w_key)?;
    let rows = shape[0];
    let cols = shape[1];
    let full_bf16 = if dt == "F8_E4M3" {
        let sk = scale_key.unwrap();
        let (sdt, sshape, sraw) = fetch_key(shard, pending, &sk)?;
        let f32s = dequant_fp8_full(rows, cols, &raw, &sdt, &sshape, &sraw)?;
        f32s.into_iter().map(f32_to_bf16).collect::<Vec<u16>>()
    } else {
        decode_to_bf16(&dt, &raw)?
    };
    let rows_per_rank = GLM53_LOCAL_HEADS * (GLM53_NOPE + GLM53_V_HEAD_DIM);
    for rank in 0..4 {
        let r0 = rank * rows_per_rank;
        let r1 = r0 + rows_per_rank;
        sink.on_cpu_bf16(
            rank,
            CpuTensorKind::KvB,
            layer,
            &full_bf16[r0 * cols..r1 * cols],
        )?;
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LinearRole {
    Qa,
    Kva,
    Qb,
    OProj,
    IdxWq,
    DenseGate,
    DenseUp,
    DenseDown,
    ExpertGate,
    ExpertUp,
    ExpertDown,
    LmHead,
}

fn find_scale_key(
    shard: &SingleShard,
    pending: &HashMap<String, PendingTensor>,
    stem: &str,
) -> Option<String> {
    for sfx in [".weight_scale_inv", ".scale_inv", ".weight_scale"] {
        let k = format!("{stem}{sfx}");
        if has_key(shard, pending, &k) {
            return Some(k);
        }
    }
    None
}

fn emit_linear<S: ShardSink>(
    shard: &SingleShard,
    stem: &str,
    role: LinearRole,
    layer: usize,
    sub_idx: usize,
    pending: &mut HashMap<String, PendingTensor>,
    sink: &mut S,
) -> Result<(), String> {
    let w_key = format!("{stem}.weight");
    let ws_key = format!("{stem}.weight_scale");
    let ws2_key = format!("{stem}.weight_scale_2");
    let wg_key = format!("{stem}.weight_global_scale");

    if !has_key(shard, pending, &w_key) {
        for k in [
            &ws_key,
            &ws2_key,
            &wg_key,
            &format!("{stem}.weight_scale_inv"),
            &format!("{stem}.scale_inv"),
        ] {
            stash_if_in_shard(shard, pending, k)?;
        }
        return Ok(());
    }

    let w_dtype = shard
        .entries
        .get(&w_key)
        .map(|e| e.dtype.clone())
        .or_else(|| pending.get(&w_key).map(|p| p.dtype.clone()))
        .unwrap();

    // Case 1: ModelOpt NVFP4 (U8 weight + F8_E4M3 weight_scale.
    if w_dtype == "U8" {
        if !has_key(shard, pending, &ws_key)
            || (!has_key(shard, pending, &ws2_key) && !has_key(shard, pending, &wg_key))
        {
            for k in [&w_key, &ws_key, &ws2_key, &wg_key] {
                stash_if_in_shard(shard, pending, k)?;
            }
            return Ok(());
        }
        let (_, w_shape, w_raw) = fetch_key(shard, pending, &w_key)?;
        let (_, s_shape, s_raw) = fetch_key(shard, pending, &ws_key)?;
        let gs = if has_key(shard, pending, &ws2_key) {
            let (dt, _, raw) = fetch_key(shard, pending, &ws2_key)?;
            decode_to_f32(&dt, &raw)?[0]
        } else {
            let (dt, _, raw) = fetch_key(shard, pending, &wg_key)?;
            1.0 / decode_to_f32(&dt, &raw)?[0]
        };
        return slice_and_emit_nvfp4(
            role, layer, sub_idx, &w_shape, &w_raw, &s_shape, &s_raw, gs, sink,
        );
    }

    // Case 2: FP8 block-scaled or BF16/F16/F32 -> dequant &.
    let fp8_scale_key = if w_dtype == "F8_E4M3" {
        let sk = find_scale_key(shard, pending, stem);
        if sk.is_none() {
            stash_if_in_shard(shard, pending, &w_key)?;
            return Ok(());
        }
        sk
    } else {
        None
    };

    let (dt, shape, raw) = fetch_key(shard, pending, &w_key)?;
    let (rows, cols) = (shape[0], shape[1]);
    let mat = if dt == "F8_E4M3" {
        let sk = fp8_scale_key.unwrap();
        let (sdt, sshape, sraw) = fetch_key(shard, pending, &sk)?;
        dequant_fp8_full(rows, cols, &raw, &sdt, &sshape, &sraw)?
    } else {
        decode_to_f32(&dt, &raw)?
    };
    slice_and_emit_f32(role, layer, sub_idx, rows, cols, &mat, sink)
}

fn emit_tp4<S, F>(
    kind: SlabKind,
    layer: usize,
    sub_idx: usize,
    f: F,
    sink: &mut S,
) -> Result<(), String>
where
    S: ShardSink,
    F: Fn(usize) -> (f32, Vec<u8>, Vec<u8>),
{
    for r in 0..4 {
        let (gs, w, s) = f(r);
        sink.on_nvfp4_slab(r, kind, layer, sub_idx, gs, &w, &s)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn slice_and_emit_nvfp4<S: ShardSink>(
    role: LinearRole,
    layer: usize,
    sub_idx: usize,
    w_shape: &[usize],
    w_raw: &[u8],
    s_shape: &[usize],
    s_raw: &[u8],
    gs: f32,
    sink: &mut S,
) -> Result<(), String> {
    let w_src_stride = w_shape[1];
    let s_src_stride = s_shape[1];
    let copy_slice = |r0: usize,
                      r1: usize,
                      c0: usize,
                      c1: usize,
                      pad_rows: usize,
                      pad_k: usize|
     -> (Vec<u8>, Vec<u8>) {
        let w_dst_stride = pad_k / 2;
        let s_dst_stride = pad_k.next_multiple_of(512) / 16;
        let mut w_out = vec![0u8; pad_rows * w_dst_stride];
        let mut s_out = vec![0u8; pad_rows * s_dst_stride];
        let nr = r1 - r0;
        let nc = c1 - c0;
        let wc = nc / 2;
        let sc = nc / 16;
        for r in 0..nr {
            let gr = r0 + r;
            let wo = gr * w_src_stride + c0 / 2;
            w_out[r * w_dst_stride..r * w_dst_stride + wc].copy_from_slice(&w_raw[wo..wo + wc]);
            let so = gr * s_src_stride + c0 / 16;
            s_out[r * s_dst_stride..r * s_dst_stride + sc].copy_from_slice(&s_raw[so..so + sc]);
        }
        (w_out, s_out)
    };

    match role {
        LinearRole::Qa => {
            let (w, s) = copy_slice(
                0,
                GLM53_Q_LATENT,
                0,
                GLM53_HIDDEN,
                GLM53_Q_LATENT,
                GLM53_HIDDEN,
            );
            for r in 0..4 {
                sink.on_nvfp4_slab(r, SlabKind::Qa, layer, 0, gs, &w, &s)?;
            }
        }
        LinearRole::Kva => {
            let (w, s) = copy_slice(
                0,
                GLM53_KV_A_RAW,
                0,
                GLM53_HIDDEN,
                GLM53_KV_A_RAW,
                GLM53_HIDDEN,
            );
            for r in 0..4 {
                sink.on_nvfp4_slab(r, SlabKind::Kva, layer, 0, gs, &w, &s)?;
            }
        }
        LinearRole::IdxWq => {
            let (w, s) = copy_slice(
                0,
                GLM53_Q_TP4,
                0,
                GLM53_Q_LATENT,
                GLM53_Q_TP4,
                GLM53_Q_LATENT,
            );
            for r in 0..4 {
                sink.on_nvfp4_slab(r, SlabKind::IdxWq, layer, 0, gs, &w, &s)?;
            }
        }
        LinearRole::Qb => emit_tp4(
            SlabKind::Qb,
            layer,
            0,
            |r| {
                let (w, s) = copy_slice(
                    r * GLM53_Q_TP4,
                    (r + 1) * GLM53_Q_TP4,
                    0,
                    GLM53_Q_LATENT,
                    GLM53_Q_TP4,
                    GLM53_Q_LATENT,
                );
                (gs, w, s)
            },
            sink,
        )?,
        LinearRole::OProj => emit_tp4(
            SlabKind::OProj,
            layer,
            0,
            |r| {
                let (w, s) = copy_slice(
                    0,
                    GLM53_HIDDEN,
                    r * GLM53_O_TP4_IN,
                    (r + 1) * GLM53_O_TP4_IN,
                    GLM53_HIDDEN,
                    GLM53_O_TP4_IN,
                );
                (gs, w, s)
            },
            sink,
        )?,
        LinearRole::DenseGate | LinearRole::DenseUp => {
            let kind = if role == LinearRole::DenseGate {
                SlabKind::DenseGate
            } else {
                SlabKind::DenseUp
            };
            emit_tp4(
                kind,
                layer,
                0,
                |r| {
                    let (w, s) = copy_slice(
                        r * GLM53_DENSE_INNER_RAW,
                        (r + 1) * GLM53_DENSE_INNER_RAW,
                        0,
                        GLM53_HIDDEN,
                        GLM53_DENSE_INNER_RAW,
                        GLM53_HIDDEN,
                    );
                    (gs, w, s)
                },
                sink,
            )?;
        }
        LinearRole::DenseDown => {
            emit_tp4(
                SlabKind::DenseDown,
                layer,
                0,
                |r| {
                    let (w, s) = copy_slice(
                        0,
                        GLM53_HIDDEN,
                        r * GLM53_DENSE_INNER_RAW,
                        (r + 1) * GLM53_DENSE_INNER_RAW,
                        GLM53_HIDDEN,
                        GLM53_DENSE_INNER_PAD,
                    );
                    (gs, w, s)
                },
                sink,
            )?;
        }
        LinearRole::ExpertGate | LinearRole::ExpertUp => {
            let kind = if role == LinearRole::ExpertGate {
                SlabKind::ExpertGate
            } else {
                SlabKind::ExpertUp
            };
            emit_tp4(
                kind,
                layer,
                sub_idx,
                |r| {
                    let (w, s) = copy_slice(
                        r * GLM53_MOE_INNER,
                        (r + 1) * GLM53_MOE_INNER,
                        0,
                        GLM53_HIDDEN,
                        GLM53_MOE_INNER,
                        GLM53_HIDDEN,
                    );
                    (gs, w, s)
                },
                sink,
            )?;
        }
        LinearRole::ExpertDown => {
            emit_tp4(
                SlabKind::ExpertDown,
                layer,
                sub_idx,
                |r| {
                    let (w, s) = copy_slice(
                        0,
                        GLM53_HIDDEN,
                        r * GLM53_MOE_INNER,
                        (r + 1) * GLM53_MOE_INNER,
                        GLM53_HIDDEN,
                        GLM53_MOE_INNER,
                    );
                    (gs, w, s)
                },
                sink,
            )?;
        }
        LinearRole::LmHead => {
            for r in 0..4 {
                let v_base = r * GLM53_VOCAB_TP4_RAW;
                for ch in 0..GLM53_VOCAB_CHUNKS {
                    let r0 = v_base + ch * GLM53_VOCAB_CHUNK;
                    let r1 = (r0 + GLM53_VOCAB_CHUNK).min(v_base + GLM53_VOCAB_TP4_RAW);
                    let (w, s) =
                        copy_slice(r0, r1, 0, GLM53_HIDDEN, GLM53_VOCAB_CHUNK, GLM53_HIDDEN);
                    sink.on_nvfp4_slab(r, SlabKind::LmHeadChunk, 0, ch, gs, &w, &s)?;
                }
            }
        }
    }
    Ok(())
}

fn slice_and_emit_f32<S: ShardSink>(
    role: LinearRole,
    layer: usize,
    sub_idx: usize,
    _rows: usize,
    cols: usize,
    mat: &[f32],
    sink: &mut S,
) -> Result<(), String> {
    let pack_slice = |r0: usize,
                      r1: usize,
                      c0: usize,
                      c1: usize,
                      pad_rows: usize,
                      pad_k: usize|
     -> (f32, Vec<u8>, Vec<u8>) {
        let nr = r1 - r0;
        let nc = c1 - c0;
        let mut sub = vec![0.0f32; nr * nc];
        let mut amax = 0.0f32;
        for r in 0..nr {
            let src = &mat[(r0 + r) * cols + c0..(r0 + r) * cols + c1];
            sub[r * nc..(r + 1) * nc].copy_from_slice(src);
            for &v in src {
                amax = amax.max(v.abs());
            }
        }
        let gs = (amax / (6.0 * 448.0)).max(1e-12);
        let mut w_out = vec![0u8; pad_rows * (pad_k / 2)];
        let mut s_out = vec![0u8; pad_rows * (pad_k.next_multiple_of(512) / 16)];
        pack_f32_nvfp4(&sub, nr, nc, pad_rows, pad_k, gs, &mut w_out, &mut s_out);
        (gs, w_out, s_out)
    };

    match role {
        LinearRole::Qa => {
            let (gs, w, s) = pack_slice(
                0,
                GLM53_Q_LATENT,
                0,
                GLM53_HIDDEN,
                GLM53_Q_LATENT,
                GLM53_HIDDEN,
            );
            for r in 0..4 {
                sink.on_nvfp4_slab(r, SlabKind::Qa, layer, 0, gs, &w, &s)?;
            }
        }
        LinearRole::Kva => {
            let (gs, w, s) = pack_slice(
                0,
                GLM53_KV_A_RAW,
                0,
                GLM53_HIDDEN,
                GLM53_KV_A_RAW,
                GLM53_HIDDEN,
            );
            for r in 0..4 {
                sink.on_nvfp4_slab(r, SlabKind::Kva, layer, 0, gs, &w, &s)?;
            }
        }
        LinearRole::IdxWq => {
            let (gs, w, s) = pack_slice(
                0,
                GLM53_Q_TP4,
                0,
                GLM53_Q_LATENT,
                GLM53_Q_TP4,
                GLM53_Q_LATENT,
            );
            for r in 0..4 {
                sink.on_nvfp4_slab(r, SlabKind::IdxWq, layer, 0, gs, &w, &s)?;
            }
        }
        LinearRole::Qb => emit_tp4(
            SlabKind::Qb,
            layer,
            0,
            |r| {
                pack_slice(
                    r * GLM53_Q_TP4,
                    (r + 1) * GLM53_Q_TP4,
                    0,
                    GLM53_Q_LATENT,
                    GLM53_Q_TP4,
                    GLM53_Q_LATENT,
                )
            },
            sink,
        )?,
        LinearRole::OProj => emit_tp4(
            SlabKind::OProj,
            layer,
            0,
            |r| {
                pack_slice(
                    0,
                    GLM53_HIDDEN,
                    r * GLM53_O_TP4_IN,
                    (r + 1) * GLM53_O_TP4_IN,
                    GLM53_HIDDEN,
                    GLM53_O_TP4_IN,
                )
            },
            sink,
        )?,
        LinearRole::DenseGate | LinearRole::DenseUp => {
            let kind = if role == LinearRole::DenseGate {
                SlabKind::DenseGate
            } else {
                SlabKind::DenseUp
            };
            emit_tp4(
                kind,
                layer,
                0,
                |r| {
                    pack_slice(
                        r * GLM53_DENSE_INNER_RAW,
                        (r + 1) * GLM53_DENSE_INNER_RAW,
                        0,
                        GLM53_HIDDEN,
                        GLM53_DENSE_INNER_RAW,
                        GLM53_HIDDEN,
                    )
                },
                sink,
            )?;
        }
        LinearRole::DenseDown => {
            emit_tp4(
                SlabKind::DenseDown,
                layer,
                0,
                |r| {
                    pack_slice(
                        0,
                        GLM53_HIDDEN,
                        r * GLM53_DENSE_INNER_RAW,
                        (r + 1) * GLM53_DENSE_INNER_RAW,
                        GLM53_HIDDEN,
                        GLM53_DENSE_INNER_PAD,
                    )
                },
                sink,
            )?;
        }
        LinearRole::ExpertGate | LinearRole::ExpertUp => {
            let kind = if role == LinearRole::ExpertGate {
                SlabKind::ExpertGate
            } else {
                SlabKind::ExpertUp
            };
            emit_tp4(
                kind,
                layer,
                sub_idx,
                |r| {
                    pack_slice(
                        r * GLM53_MOE_INNER,
                        (r + 1) * GLM53_MOE_INNER,
                        0,
                        GLM53_HIDDEN,
                        GLM53_MOE_INNER,
                        GLM53_HIDDEN,
                    )
                },
                sink,
            )?;
        }
        LinearRole::ExpertDown => {
            emit_tp4(
                SlabKind::ExpertDown,
                layer,
                sub_idx,
                |r| {
                    pack_slice(
                        0,
                        GLM53_HIDDEN,
                        r * GLM53_MOE_INNER,
                        (r + 1) * GLM53_MOE_INNER,
                        GLM53_HIDDEN,
                        GLM53_MOE_INNER,
                    )
                },
                sink,
            )?;
        }
        LinearRole::LmHead => {
            for r in 0..4 {
                let v_base = r * GLM53_VOCAB_TP4_RAW;
                for ch in 0..GLM53_VOCAB_CHUNKS {
                    let r0 = v_base + ch * GLM53_VOCAB_CHUNK;
                    let r1 = (r0 + GLM53_VOCAB_CHUNK).min(v_base + GLM53_VOCAB_TP4_RAW);
                    let (gs, w, s) =
                        pack_slice(r0, r1, 0, GLM53_HIDDEN, GLM53_VOCAB_CHUNK, GLM53_HIDDEN);
                    sink.on_nvfp4_slab(r, SlabKind::LmHeadChunk, 0, ch, gs, &w, &s)?;
                }
            }
        }
    }
    Ok(())
}
