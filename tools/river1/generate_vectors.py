#!/usr/bin/env python3
"""Deterministic CPU-only golden reference vector generator for River-1 Base.

Runs the upstream HF reference implementation at
<RIVER1_META_DIR>/modeling_river1.py
with fixed seeds on CPU (0 GPUs) and writes exact BF16 and FP32 reference
vectors for all 6 River-1 Tessera primitives (a)-(f).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import torch.nn.functional as F

META_DIR = Path(
    os.environ.get("RIVER1_META_DIR", "./river1-meta")
)
OUT_DIR = Path(
    os.environ.get("RIVER1_OUT_DIR", "./river1-vectors")
)


def load_river1_modules():
    """Import configuration_river1, numerics_river1, modeling_river1 as a package."""
    pkg_name = "river1_ref"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(META_DIR)]
    sys.modules[pkg_name] = pkg

    mods = {}
    for mod_name in ("configuration_river1", "numerics_river1", "modeling_river1"):
        full = f"{pkg_name}.{mod_name}"
        spec = importlib.util.spec_from_file_location(full, META_DIR / f"{mod_name}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        setattr(pkg, mod_name, mod)
        mods[mod_name] = mod
    return mods["configuration_river1"], mods["numerics_river1"], mods["modeling_river1"]


def pack_tensor(t: torch.Tensor) -> dict:
    """Serialize a CPU tensor with exact IEEE-754 bit representations."""
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        u16 = t.view(torch.uint16).reshape(-1).tolist()
        f32 = t.float().reshape(-1).tolist()
        return {
            "dtype": "bf16",
            "shape": list(t.shape),
            "bf16_u16": u16,
            "f32": f32,
        }
    if t.dtype == torch.float32:
        u32 = t.view(torch.uint32).reshape(-1).tolist()
        return {
            "dtype": "f32",
            "shape": list(t.shape),
            "f32_u32": u32,
            "f32": t.reshape(-1).tolist(),
        }
    if t.dtype in (torch.int64, torch.int32):
        return {
            "dtype": "i64",
            "shape": list(t.shape),
            "i64": t.to(torch.int64).reshape(-1).tolist(),
        }
    raise TypeError(f"Unsupported dtype {t.dtype}")


def rand_tensor(gen: torch.Generator, shape: tuple[int, ...], scale: float = 0.25) -> torch.Tensor:
    return torch.randn(shape, generator=gen, dtype=torch.float32) * scale


def cast_module_params(mod: torch.nn.Module, dtype: torch.dtype) -> None:
    with torch.no_grad():
        for p in mod.parameters():
            p.data = p.data.to(dtype)


def fill_module_params(mod: torch.nn.Module, gen: torch.Generator, scale: float = 0.2) -> None:
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if name.endswith("norm.weight"):
                p.data.copy_(1.0 + rand_tensor(gen, tuple(p.shape), 0.1))
            else:
                p.data.copy_(rand_tensor(gen, tuple(p.shape), scale))


def plain_linear(x: torch.Tensor, w: torch.Tensor, _name: str) -> torch.Tensor:
    return x @ w.to(x.dtype)


def gen_primitive_a(cfg_mod, num_mod, mdl_mod) -> dict:
    """Primitive (a): Projected-MLA with NoPE + clipped SSMax."""
    gen = torch.Generator().manual_seed(461_001)
    # A1: Standalone apply_ssmax across clip boundary (pos=4095)
    positions_a1 = torch.tensor(
        [0, 1, 1024, 2047, 4094, 4095, 4096, 4097, 8192, 65536, 1048575],
        dtype=torch.long,
    )
    q_a1_f32 = rand_tensor(gen, (len(positions_a1), 4, 8), 0.5)
    q_a1_bf16 = q_a1_f32.to(torch.bfloat16)

    a1 = {
        "positions": pack_tensor(positions_a1),
        "ssmax_length": mdl_mod.SSMAX_LENGTH,
        "ssmax_exponent": mdl_mod.SSMAX_EXPONENT,
        "ssmax_clip_divisor": mdl_mod.SSMAX_CLIP_DIVISOR,
        "f32": {
            "q_in": pack_tensor(q_a1_f32),
            "q_clipped": pack_tensor(mdl_mod.apply_ssmax(q_a1_f32, positions_a1, clipped=True)),
            "q_unclipped": pack_tensor(mdl_mod.apply_ssmax(q_a1_f32, positions_a1, clipped=False)),
        },
        "bf16": {
            "q_in": pack_tensor(q_a1_bf16),
            "q_clipped": pack_tensor(mdl_mod.apply_ssmax(q_a1_bf16, positions_a1, clipped=True)),
            "q_unclipped": pack_tensor(mdl_mod.apply_ssmax(q_a1_bf16, positions_a1, clipped=False)),
        },
    }

    # A2: Full global projected-MLA River1Attention (layer_idx=3 -> global MLA)
    # gated_norm_sites=() isolates attention path from slice (d) gated RMSNorm.
    cfg = cfg_mod.River1Config(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        head_dim=16,
        local_kv_heads=2,
        global_kv_heads=2,
        sliding_window=4,
        global_every=4,
        final_layer_global=True,
        global_mla_projected=True,
        global_mla_latent_dim=16,
        global_mla_kv_heads=2,
        global_mla_head_dim=16,
        global_ssmax=True,
        global_ssmax_clipped=True,
        rope_on_global_layers=False,
        rotary_dim=8,
        qk_norm_eps=1e-6,
        qk_mult=1.3,
        exclusive_self_attention_eps=1e-6,
        short_conv_kernel=4,
        layer_norm_eps=1e-5,
        gated_norm_sites=(),
        numerical_contract={"fp8_gemms": "off", "engram_gate_smooth": True},
    )
    assert cfg.is_global_layer(3) and cfg.is_mla_layer(3) and cfg.layer_rotary_dim(3) == 0

    contract = num_mod.NumericalContract.from_dict(cfg.numerical_contract)
    attn_f32 = mdl_mod.River1Attention(cfg, layer_idx=3)
    cast_module_params(attn_f32, torch.float32)
    fill_module_params(attn_f32, gen, scale=0.2)

    attn_bf16 = mdl_mod.River1Attention(cfg, layer_idx=3)
    attn_off_f32 = mdl_mod.River1Attention(
        cfg_mod.River1Config(**{**cfg.to_dict(), "global_ssmax": False}), layer_idx=3
    )
    attn_off_bf16 = mdl_mod.River1Attention(
        cfg_mod.River1Config(**{**cfg.to_dict(), "global_ssmax": False}), layer_idx=3
    )
    with torch.no_grad():
        for (n1, p1), (n2, p2), (_, p3), (_, p4) in zip(
            attn_f32.named_parameters(),
            attn_bf16.named_parameters(),
            attn_off_f32.named_parameters(),
            attn_off_bf16.named_parameters(),
        ):
            assert n1 == n2
            p2.data.copy_(p1.data.to(torch.bfloat16))
            p3.data = p1.data.clone()
            p4.data.copy_(p1.data.to(torch.bfloat16))

    t_len = 8
    read_f32 = rand_tensor(gen, (t_len, 64), 0.3)
    read_bf16 = read_f32.to(torch.bfloat16)
    pos_zero = torch.arange(t_len, dtype=torch.long)
    # Start at pos=0 so doc_pos = pos_clip genuinely crosses 4095 -> 4096 -> 1M.
    pos_clip = torch.tensor(
        [0, 4095, 4096, 8192, 32768, 65536, 262144, 1048575], dtype=torch.long
    )
    docs = torch.zeros(t_len, dtype=torch.long)

    def run_attn(mod, read, pos, d_ids=docs, sizes=(5, 1, 1, 1)):
        with torch.no_grad():
            full_out = mod(read, pos, d_ids, linear_fn=plain_linear, contract=contract, layer_cache=None)
            lcache = mdl_mod._River1LayerCache()
            chunks = []
            cur = 0
            for sz in sizes:
                c_out = mod(
                    read[cur : cur + sz],
                    pos[cur : cur + sz],
                    d_ids[cur : cur + sz],
                    linear_fn=plain_linear,
                    contract=contract,
                    layer_cache=lcache,
                )
                chunks.append(c_out)
                cur += sz
            chunked_out = torch.cat(chunks, dim=0)
            max_chunk_diff = float((full_out.float() - chunked_out.float()).abs().max().item())
            return full_out, chunked_out, max_chunk_diff

    out0_f32, ch0_f32, diff0_f32 = run_attn(attn_f32, read_f32, pos_zero)
    outc_f32, chc_f32, diffc_f32 = run_attn(attn_f32, read_f32, pos_clip)
    outc_off_f32, _, _ = run_attn(attn_off_f32, read_f32, pos_clip)
    out0_bf16, ch0_bf16, diff0_bf16 = run_attn(attn_bf16, read_bf16, pos_zero)
    outc_bf16, chc_bf16, diffc_bf16 = run_attn(attn_bf16, read_bf16, pos_clip)
    outc_off_bf16, _, _ = run_attn(attn_off_bf16, read_bf16, pos_clip)
    clip_delta_f32 = float((outc_f32 - outc_off_f32).abs().max().item())
    clip_delta_bf16 = float((outc_bf16.float() - outc_off_bf16.float()).abs().max().item())
    assert clip_delta_f32 > 1e-2, f"clipped ssmax inactive in f32: {clip_delta_f32}"
    assert clip_delta_bf16 > 1e-2, f"clipped ssmax inactive in bf16: {clip_delta_bf16}"

    # A3: Contiguous active ssmax > 1.0 (unclipped, T=64) for forward + step parity.
    cfg_un = cfg_mod.River1Config(**{**cfg.to_dict(), "global_ssmax_clipped": False})
    cfg_un_off = cfg_mod.River1Config(**{**cfg.to_dict(), "global_ssmax": False})
    attn_un_f32 = mdl_mod.River1Attention(cfg_un, layer_idx=3)
    cast_module_params(attn_un_f32, torch.float32)
    fill_module_params(attn_un_f32, gen, scale=0.32)
    attn_un_bf16 = mdl_mod.River1Attention(cfg_un, layer_idx=3)
    attn_un_off_f32 = mdl_mod.River1Attention(cfg_un_off, layer_idx=3)
    attn_un_off_bf16 = mdl_mod.River1Attention(cfg_un_off, layer_idx=3)
    with torch.no_grad():
        for (_, p1), (_, p2), (_, p3), (_, p4) in zip(
            attn_un_f32.named_parameters(),
            attn_un_bf16.named_parameters(),
            attn_un_off_f32.named_parameters(),
            attn_un_off_bf16.named_parameters(),
        ):
            p2.data.copy_(p1.data.to(torch.bfloat16))
            p3.data = p1.data.clone()
            p4.data.copy_(p1.data.to(torch.bfloat16))
    t_un = 64
    read_un_f32 = rand_tensor(gen, (t_un, 64), 0.5)
    read_un_bf16 = read_un_f32.to(torch.bfloat16)
    pos_un = torch.arange(t_un, dtype=torch.long)
    docs_un = torch.zeros(t_un, dtype=torch.long)
    outu_f32, chu_f32, diffu_f32 = run_attn(
        attn_un_f32, read_un_f32, pos_un, docs_un, (40, 8, 8, 8)
    )
    outu_off_f32, _, _ = run_attn(
        attn_un_off_f32, read_un_f32, pos_un, docs_un, (40, 8, 8, 8)
    )
    outu_bf16, chu_bf16, diffu_bf16 = run_attn(
        attn_un_bf16, read_un_bf16, pos_un, docs_un, (40, 8, 8, 8)
    )
    outu_off_bf16, _, _ = run_attn(
        attn_un_off_bf16, read_un_bf16, pos_un, docs_un, (40, 8, 8, 8)
    )
    un_delta_f32 = float((outu_f32 - outu_off_f32).abs().max().item())
    un_delta_bf16 = float((outu_bf16.float() - outu_off_bf16.float()).abs().max().item())
    assert un_delta_f32 > 1e-2, f"unclipped ssmax inactive in f32: {un_delta_f32}"
    assert un_delta_bf16 > 1e-2, f"unclipped ssmax inactive in bf16: {un_delta_bf16}"

    def export_weights(mod):
        return {
            "norm_weight": pack_tensor(mod.norm.weight),
            "w_q": pack_tensor(mod.w_q),
            "w_c": pack_tensor(mod.w_c),
            "sconv_c_w0": pack_tensor(mod.sconv_c.weight[0]),
            "sconv_c_w1": pack_tensor(mod.sconv_c.weight[1]),
            "sconv_c_w2": pack_tensor(mod.sconv_c.weight[2]),
            "sconv_c_w3": pack_tensor(mod.sconv_c.weight[3]),
            "w_k": pack_tensor(mod.w_k),
            "w_v": pack_tensor(mod.w_v),
            "attn_gate": pack_tensor(mod.attn_gate),
            "w_o": pack_tensor(mod.w_o),
        }

    return {
        "primitive": "a_projected_mla_nope_clipped_ssmax",
        "owner": "ours",
        "seed": 461_001,
        "a1_ssmax": a1,
        "a2_global_mla": {
            "config": {
                "hidden_size": 64,
                "num_heads": 4,
                "global_mla_latent_dim": 16,
                "global_mla_kv_heads": 2,
                "global_mla_head_dim": 16,
                "qk_norm_eps": 1e-6,
                "qk_mult": 1.3,
                "exclusive_self_attention_eps": 1e-6,
                "short_conv_kernel": 4,
                "layer_norm_eps": 1e-5,
                "rope_on_global_layers": False,
                "global_ssmax": True,
                "global_ssmax_clipped": True,
            },
            "positions_zero": pack_tensor(pos_zero),
            "positions_clip_crossing": pack_tensor(pos_clip),
            "docs": pack_tensor(docs),
            "f32": {
                "weights": export_weights(attn_f32),
                "read": pack_tensor(read_f32),
                "out_pos_zero": pack_tensor(out0_f32),
                "out_pos_zero_chunked": pack_tensor(ch0_f32),
                "chunk_max_abs_diff_zero": diff0_f32,
                "out_pos_clip": pack_tensor(outc_f32),
                "out_pos_clip_chunked": pack_tensor(chc_f32),
                "out_pos_clip_ssmax_off": pack_tensor(outc_off_f32),
                "clip_vs_ssmax_off_max_abs_diff": clip_delta_f32,
                "chunk_max_abs_diff_clip": diffc_f32,
            },
            "bf16": {
                "weights": export_weights(attn_bf16),
                "read": pack_tensor(read_bf16),
                "out_pos_zero": pack_tensor(out0_bf16),
                "out_pos_zero_chunked": pack_tensor(ch0_bf16),
                "chunk_max_abs_diff_zero": diff0_bf16,
                "out_pos_clip": pack_tensor(outc_bf16),
                "out_pos_clip_chunked": pack_tensor(chc_bf16),
                "out_pos_clip_ssmax_off": pack_tensor(outc_off_bf16),
                "clip_vs_ssmax_off_max_abs_diff": clip_delta_bf16,
                "chunk_max_abs_diff_clip": diffc_bf16,
            },
        },
        "a3_global_mla_ssmax_active": {
            "config": {
                "hidden_size": 64,
                "num_heads": 4,
                "global_mla_latent_dim": 16,
                "global_mla_kv_heads": 2,
                "global_mla_head_dim": 16,
                "qk_norm_eps": 1e-6,
                "qk_mult": 1.3,
                "exclusive_self_attention_eps": 1e-6,
                "short_conv_kernel": 4,
                "layer_norm_eps": 1e-5,
                "rope_on_global_layers": False,
                "global_ssmax": True,
                "global_ssmax_clipped": False,
            },
            "positions": pack_tensor(pos_un),
            "docs": pack_tensor(docs_un),
            "f32": {
                "weights": export_weights(attn_un_f32),
                "read": pack_tensor(read_un_f32),
                "out": pack_tensor(outu_f32),
                "out_chunked": pack_tensor(chu_f32),
                "out_ssmax_off": pack_tensor(outu_off_f32),
                "active_vs_ssmax_off_max_abs_diff": un_delta_f32,
                "chunk_max_abs_diff": diffu_f32,
            },
            "bf16": {
                "weights": export_weights(attn_un_bf16),
                "read": pack_tensor(read_un_bf16),
                "out": pack_tensor(outu_bf16),
                "out_chunked": pack_tensor(chu_bf16),
                "out_ssmax_off": pack_tensor(outu_off_bf16),
                "active_vs_ssmax_off_max_abs_diff": un_delta_bf16,
                "chunk_max_abs_diff": diffu_bf16,
            },
        },
    }


def gen_primitive_b(cfg_mod, num_mod, mdl_mod) -> dict:
    """Primitive (b): Exclusive Self-Attention + per-head 2*sigmoid gate + local SWA."""
    gen = torch.Generator().manual_seed(461_002)
    eps = 1e-6

    # B1: Standalone XSA + per-head 2*sigmoid gate (including zero-V and parallel-V rows)
    t_len, heads, kv, hd = 8, 4, 2, 16
    group = heads // kv
    y_f32 = rand_tensor(gen, (t_len, heads, hd), 0.5)
    v_f32 = rand_tensor(gen, (t_len, kv, hd), 0.5)
    gate_f32 = rand_tensor(gen, (t_len, heads, 1), 1.0)
    # Row 0: zero value vector -> along must be 0
    v_f32[0].zero_()
    # Row 1: y parallel to v -> y - along ~ 0
    v_f32[1] = rand_tensor(gen, (kv, hd), 0.5)
    y_f32[1] = v_f32[1].repeat_interleave(group, 0) * 2.5

    def run_xsa_gate(y: torch.Tensor, v: torch.Tensor, gate: torch.Tensor):
        own = v.repeat_interleave(group, 1)
        dot = (y * own).sum(-1, keepdim=True)
        along = dot / ((own * own).sum(-1, keepdim=True) + eps) * own
        xsa = y - along
        gated = xsa * (torch.sigmoid(gate) * 2.0)
        return xsa, gated

    xsa_f32, gated_f32 = run_xsa_gate(y_f32, v_f32, gate_f32)
    y_bf16, v_bf16, gate_bf16 = y_f32.to(torch.bfloat16), v_f32.to(torch.bfloat16), gate_f32.to(torch.bfloat16)
    xsa_bf16, gated_bf16 = run_xsa_gate(y_bf16, v_bf16, gate_bf16)

    # B2: Full local SWA GQA River1Attention (layer_idx=0, sliding_window=4)
    # Generate both rotary_dim=0 (isolates (b)+(c) from (e)) and rotary_dim=8 (integrated).
    def build_local_case(rotary_dim: int):
        cfg = cfg_mod.River1Config(
            vocab_size=64,
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            head_dim=16,
            local_kv_heads=2,
            global_kv_heads=2,
            sliding_window=4,
            global_every=4,
            final_layer_global=True,
            rope_theta=10000.0,
            rotary_dim=rotary_dim,
            rope_on_global_layers=False,
            qk_norm_eps=1e-6,
            qk_mult=1.3,
            exclusive_self_attention_eps=1e-6,
            short_conv_kernel=4,
            layer_norm_eps=1e-5,
            gated_norm_sites=(),
            numerical_contract={"fp8_gemms": "off", "engram_gate_smooth": True},
        )
        assert not cfg.is_global_layer(0) and cfg.layer_rotary_dim(0) == rotary_dim
        contract = num_mod.NumericalContract.from_dict(cfg.numerical_contract)
        attn_f32 = mdl_mod.River1Attention(cfg, layer_idx=0)
        cast_module_params(attn_f32, torch.float32)
        fill_module_params(attn_f32, gen, scale=0.2)
        attn_bf16 = mdl_mod.River1Attention(cfg, layer_idx=0)
        with torch.no_grad():
            for p1, p2 in zip(attn_f32.parameters(), attn_bf16.parameters()):
                p2.data.copy_(p1.data.to(torch.bfloat16))

        read_f32 = rand_tensor(gen, (t_len, 64), 0.3)
        read_bf16 = read_f32.to(torch.bfloat16)
        pos = torch.arange(t_len, dtype=torch.long)
        docs = torch.zeros(t_len, dtype=torch.long)

        def run_local(mod, read):
            with torch.no_grad():
                full_out = mod(read, pos, docs, linear_fn=plain_linear, contract=contract, layer_cache=None)
                lcache = mdl_mod._River1LayerCache()
                chunks = []
                cur = 0
                for sz in (5, 1, 1, 1):
                    chunks.append(
                        mod(
                            read[cur : cur + sz],
                            pos[cur : cur + sz],
                            docs[cur : cur + sz],
                            linear_fn=plain_linear,
                            contract=contract,
                            layer_cache=lcache,
                        )
                    )
                    cur += sz
                ch_out = torch.cat(chunks, dim=0)
                diff = float((full_out.float() - ch_out.float()).abs().max().item())
                return full_out, ch_out, diff

        out_f32, ch_f32, diff_f32 = run_local(attn_f32, read_f32)
        out_bf16, ch_bf16, diff_bf16 = run_local(attn_bf16, read_bf16)

        def export_w(mod):
            return {
                "norm_weight": pack_tensor(mod.norm.weight),
                "w_q": pack_tensor(mod.w_q),
                "w_k": pack_tensor(mod.w_k),
                "sconv_k_w0": pack_tensor(mod.sconv_k.weight[0]),
                "sconv_k_w1": pack_tensor(mod.sconv_k.weight[1]),
                "sconv_k_w2": pack_tensor(mod.sconv_k.weight[2]),
                "sconv_k_w3": pack_tensor(mod.sconv_k.weight[3]),
                "w_v": pack_tensor(mod.w_v),
                "attn_gate": pack_tensor(mod.attn_gate),
                "w_o": pack_tensor(mod.w_o),
            }

        return {
            "config": {
                "hidden_size": 64,
                "num_heads": 4,
                "local_kv_heads": 2,
                "head_dim": 16,
                "sliding_window": 4,
                "rotary_dim": rotary_dim,
                "rope_theta": 10000.0,
                "qk_norm_eps": 1e-6,
                "qk_mult": 1.3,
                "exclusive_self_attention_eps": 1e-6,
                "short_conv_kernel": 4,
                "layer_norm_eps": 1e-5,
            },
            "positions": pack_tensor(pos),
            "docs": pack_tensor(docs),
            "f32": {
                "weights": export_w(attn_f32),
                "read": pack_tensor(read_f32),
                "out": pack_tensor(out_f32),
                "out_chunked": pack_tensor(ch_f32),
                "chunk_max_abs_diff": diff_f32,
            },
            "bf16": {
                "weights": export_w(attn_bf16),
                "read": pack_tensor(read_bf16),
                "out": pack_tensor(out_bf16),
                "out_chunked": pack_tensor(ch_bf16),
                "chunk_max_abs_diff": diff_bf16,
            },
        }

    return {
        "primitive": "b_xsa_and_per_head_2sigmoid_gate",
        "owner": "ours",
        "seed": 461_002,
        "b1_standalone_xsa_gate": {
            "exclusive_self_attention_eps": eps,
            "heads": heads,
            "kv_heads": kv,
            "head_dim": hd,
            "f32": {
                "y_in": pack_tensor(y_f32),
                "v_in": pack_tensor(v_f32),
                "gate_in": pack_tensor(gate_f32),
                "y_xsa": pack_tensor(xsa_f32),
                "y_gated": pack_tensor(gated_f32),
            },
            "bf16": {
                "y_in": pack_tensor(y_bf16),
                "v_in": pack_tensor(v_bf16),
                "gate_in": pack_tensor(gate_bf16),
                "y_xsa": pack_tensor(xsa_bf16),
                "y_gated": pack_tensor(gated_bf16),
            },
        },
        "b2_local_swa_nope": build_local_case(rotary_dim=0),
        "b3_local_swa_with_rope": build_local_case(rotary_dim=8),
    }


def gen_primitive_c(mdl_mod) -> dict:
    """Primitive (c): 4-tap document-causal short conv."""
    gen = torch.Generator().manual_seed(461_003)
    channels, ksz, t_len = 16, 4, 10
    conv_f32 = mdl_mod.River1ShortConv(channels, ksz)
    cast_module_params(conv_f32, torch.float32)
    fill_module_params(conv_f32, gen, scale=0.4)

    conv_bf16 = mdl_mod.River1ShortConv(channels, ksz)
    with torch.no_grad():
        for p1, p2 in zip(conv_f32.parameters(), conv_bf16.parameters()):
            p2.data.copy_(p1.data.to(torch.bfloat16))

    x_f32 = rand_tensor(gen, (t_len, channels), 0.5)
    x_bf16 = x_f32.to(torch.bfloat16)
    docs_single = torch.zeros(t_len, dtype=torch.long)
    docs_multi = torch.tensor([0, 0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=torch.long)

    def run_conv(mod, x, docs):
        with torch.no_grad():
            y_full, (tail_x, tail_docs) = mod(x, docs, None)
            # Chunked [4, 3, 1, 1, 1] with rolling state
            state = None
            chunks = []
            cur = 0
            for sz in (4, 3, 1, 1, 1):
                yc, state = mod(x[cur : cur + sz], docs[cur : cur + sz], state)
                chunks.append(yc)
                cur += sz
            y_chunked = torch.cat(chunks, dim=0)
            diff = float((y_full.float() - y_chunked.float()).abs().max().item())
            return y_full, y_chunked, tail_x, tail_docs, diff

    def export_conv(mod, x):
        y1, y1c, tx1, td1, d1 = run_conv(mod, x, docs_single)
        y2, y2c, tx2, td2, d2 = run_conv(mod, x, docs_multi)
        # Chronological [C, 4] layout expected by Tessera Op::Conv: [w3, w2, w1, w0]
        w_chrono = torch.stack([mod.weight[3], mod.weight[2], mod.weight[1], mod.weight[0]], dim=-1)
        return {
            "x": pack_tensor(x),
            "w0": pack_tensor(mod.weight[0]),
            "w1": pack_tensor(mod.weight[1]),
            "w2": pack_tensor(mod.weight[2]),
            "w3": pack_tensor(mod.weight[3]),
            "w_tessera_chrono_c_k": pack_tensor(w_chrono),
            "single_doc_out": pack_tensor(y1),
            "single_doc_chunked": pack_tensor(y1c),
            "single_doc_tail_x": pack_tensor(tx1),
            "single_doc_tail_docs": pack_tensor(td1),
            "single_doc_chunk_diff": d1,
            "multi_doc_out": pack_tensor(y2),
            "multi_doc_chunked": pack_tensor(y2c),
            "multi_doc_tail_x": pack_tensor(tx2),
            "multi_doc_tail_docs": pack_tensor(td2),
            "multi_doc_chunk_diff": d2,
        }

    return {
        "primitive": "c_short_conv_4tap_doc_causal",
        "owner": "ours",
        "seed": 461_003,
        "channels": channels,
        "kernel_size": ksz,
        "docs_single": pack_tensor(docs_single),
        "docs_multi": pack_tensor(docs_multi),
        "f32": export_conv(conv_f32, x_f32),
        "bf16": export_conv(conv_bf16, x_bf16),
    }


def gen_primitive_d(mdl_mod) -> dict:
    """Primitive (d): rank-128 Gated RMSNorm."""
    gen = torch.Generator().manual_seed(461_004)

    def make_case(dim: int, rank: int, t_len: int):
        eps = 1e-5
        mod_f32 = mdl_mod.River1GatedRMSNorm(dim, eps, rank)
        cast_module_params(mod_f32, torch.float32)
        fill_module_params(mod_f32, gen, scale=0.2)

        mod_bf16 = mdl_mod.River1GatedRMSNorm(dim, eps, rank)
        with torch.no_grad():
            for p1, p2 in zip(mod_f32.parameters(), mod_bf16.parameters()):
                p2.data.copy_(p1.data.to(torch.bfloat16))

        x_f32 = rand_tensor(gen, (t_len, dim), 0.5)
        x_bf16 = x_f32.to(torch.bfloat16)

        def run_case(mod, x):
            with torch.no_grad():
                y_norm = mod.norm(x)
                gate = mod.gated_norm(y_norm)
                out = mod(x)
            return {
                "x": pack_tensor(x),
                "norm_weight": pack_tensor(mod.norm.weight),
                "w_down": pack_tensor(mod.gated_norm.w_down),
                "w_up": pack_tensor(mod.gated_norm.w_up),
                "y_norm": pack_tensor(y_norm),
                "gate": pack_tensor(gate),
                "out": pack_tensor(out),
            }

        return {
            "dim": dim,
            "gate_rank": rank,
            "eps": eps,
            "f32": run_case(mod_f32, x_f32),
            "bf16": run_case(mod_bf16, x_bf16),
        }

    return {
        "primitive": "d_gated_rmsnorm",
        "slice_group": "d_e_f",
        "seed": 461_004,
        "compact_64_r16": make_case(dim=64, rank=16, t_len=6),
        "exact_rank128_d256": make_case(dim=256, rank=128, t_len=4),
    }


def gen_primitive_e(mdl_mod) -> dict:
    """Primitive (e): partial adjacent-pair RoPE (rotary_dim=64)."""
    gen = torch.Generator().manual_seed(461_005)
    head_dim = 128
    rotary_dim = 64
    rope_theta = 10000.0
    positions = torch.tensor([0, 1, 17, 2047, 65536, 1048575], dtype=torch.long)
    x_f32 = rand_tensor(gen, (len(positions), 2, head_dim), 0.5)
    x_bf16 = x_f32.to(torch.bfloat16)

    with torch.no_grad():
        out_f32 = mdl_mod.apply_partial_adjacent_rope(x_f32, positions, rotary_dim, rope_theta)
        out_bf16 = mdl_mod.apply_partial_adjacent_rope(x_bf16, positions, rotary_dim, rope_theta)
        assert torch.equal(x_f32[..., rotary_dim:], out_f32[..., rotary_dim:])
        assert torch.equal(x_bf16[..., rotary_dim:], out_bf16[..., rotary_dim:])

    return {
        "primitive": "e_partial_adjacent_rope",
        "slice_group": "d_e_f",
        "seed": 461_005,
        "head_dim": head_dim,
        "rotary_dim": rotary_dim,
        "rope_theta": rope_theta,
        "rotary_pairs": "adjacent",
        "positions": pack_tensor(positions),
        "f32": {
            "x_in": pack_tensor(x_f32),
            "x_out": pack_tensor(out_f32),
        },
        "bf16": {
            "x_in": pack_tensor(x_bf16),
            "x_out": pack_tensor(out_bf16),
        },
    }


def gen_primitive_f(cfg_mod, num_mod, mdl_mod) -> dict:
    """Primitive (f): [in, out] loader + SplitMix64 engram.json hash + engram_gate_smooth."""
    gen = torch.Generator().manual_seed(461_006)

    # F1: Exact SplitMix64 hash against real engram.json
    eh = mdl_mod.EngramHash.from_file(META_DIR / "engram.json", device="cpu")
    tokens = torch.tensor([128000, 9906, 1917, 0, 128000, 42, 1337, 65535, 128255, 7], dtype=torch.long)
    docs = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    grams_full = eh.grams(tokens, docs)
    addrs_full = eh.addresses(grams_full)

    # Incremental decode [6, 1, 1, 1, 1] with rolling history (max_ngram - 1 = 3)
    hist_tok = None
    hist_doc = None
    addr_chunks = []
    cur = 0
    for sz in (6, 1, 1, 1, 1):
        t_c = tokens[cur : cur + sz]
        d_c = docs[cur : cur + sz]
        g_c = eh.grams(t_c, d_c, history_tokens=hist_tok, history_docs=hist_doc)
        addr_chunks.append(eh.addresses(g_c))
        all_t = torch.cat([hist_tok, t_c], dim=0) if hist_tok is not None else t_c
        all_d = torch.cat([hist_doc, d_c], dim=0) if hist_doc is not None else d_c
        hist_tok = all_t[-eh.history :]
        hist_doc = all_d[-eh.history :]
        cur += sz
    addrs_inc = torch.cat(addr_chunks, dim=0)
    assert torch.equal(addrs_full, addrs_inc)

    # F2: engram_gate smooth=True vs smooth=False (including extreme magnitudes)
    dots_f32 = torch.tensor(
        [-1e10, -100.0, -4.0, -1.0, -1e-3, -1e-6, -1e-12, 0.0, 1e-12, 1e-6, 1e-3, 1.0, 4.0, 100.0, 1e10],
        dtype=torch.float32,
    )
    gate_smooth_f32 = num_mod.engram_gate(dots_f32, smooth=True)
    gate_sharp_f32 = num_mod.engram_gate(dots_f32, smooth=False)
    dots_bf16 = dots_f32.to(torch.bfloat16)
    gate_smooth_bf16 = num_mod.engram_gate(dots_bf16.float(), smooth=True).to(torch.bfloat16)
    gate_sharp_bf16 = num_mod.engram_gate(dots_bf16.float(), smooth=False).to(torch.bfloat16)

    # F3: Full River1Engram.forward + [in, out] linear convention
    cfg = cfg_mod.River1Config(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        mhc_streams=4,
        qk_norm_eps=1e-6,
        engram_config={
            "dim": 8,
            "heads": 4,
            "layers": [1],
            "max_ngram": 4,
            "table_rows": {"1": 64},
        },
        numerical_contract={"fp8_gemms": "off", "engram_gate_smooth": True},
    )
    eng_f32 = mdl_mod.River1Engram(cfg, layer_idx=1)
    cast_module_params(eng_f32, torch.float32)
    fill_module_params(eng_f32, gen, scale=0.25)

    eng_bf16 = mdl_mod.River1Engram(cfg, layer_idx=1)
    with torch.no_grad():
        for p1, p2 in zip(eng_f32.parameters(), eng_bf16.parameters()):
            p2.data.copy_(p1.data.to(torch.bfloat16))

    t_eng = 4
    lookups = (4 - 1) * 4  # 12
    x_eng_f32 = rand_tensor(gen, (t_eng, 4, 32), 0.3)
    x_eng_bf16 = x_eng_f32.to(torch.bfloat16)
    rows = torch.randint(0, 64, (t_eng, lookups), generator=gen, dtype=torch.long)

    def run_eng(mod, x):
        with torch.no_grad():
            out_smooth = mod(x, rows, linear_fn=plain_linear, qk_norm_eps=1e-6, smooth=True)
            out_sharp = mod(x, rows, linear_fn=plain_linear, qk_norm_eps=1e-6, smooth=False)
            looked = mod.table[rows]
        return {
            "x_in": pack_tensor(x),
            "looked_rows": pack_tensor(looked),
            "wkv_in_out": pack_tensor(mod.wkv),
            "wkv_tessera_out_in": pack_tensor(mod.wkv.T.contiguous()),
            "q": pack_tensor(mod.q),
            "k": pack_tensor(mod.k),
            "out_smooth": pack_tensor(out_smooth),
            "out_sharp": pack_tensor(out_sharp),
        }

    # F4: Standalone [in, out] -> [out, in] linear convention vector
    x_lin_f32 = rand_tensor(gen, (4, 16), 0.4)
    w_in_out_f32 = rand_tensor(gen, (16, 24), 0.4)
    y_lin_f32 = x_lin_f32 @ w_in_out_f32
    assert torch.allclose(y_lin_f32, F.linear(x_lin_f32, w_in_out_f32.T), atol=1e-6)
    x_lin_bf16 = x_lin_f32.to(torch.bfloat16)
    w_in_out_bf16 = w_in_out_f32.to(torch.bfloat16)
    y_lin_bf16 = x_lin_bf16 @ w_in_out_bf16

    return {
        "primitive": "f_engram_hash_gate_and_in_out_layout",
        "slice_group": "d_e_f",
        "seed": 461_006,
        "f1_splitmix64_engram_json": {
            "engram_json_sha256": hashlib.sha256((META_DIR / "engram.json").read_bytes()).hexdigest(),
            "hash_algorithm": "splitmix64-multiplicative-xor-v1",
            "layers": eh.layers,
            "max_ngram": eh.max_ngram,
            "heads": eh.heads,
            "pad_compressed_id": eh.pad,
            "tokens": pack_tensor(tokens),
            "docs": pack_tensor(docs),
            "grams": pack_tensor(grams_full),
            "addresses": pack_tensor(addrs_full),
            "incremental_exact_match": True,
        },
        "f2_engram_gate": {
            "f32": {
                "dot": pack_tensor(dots_f32),
                "gate_smooth": pack_tensor(gate_smooth_f32),
                "gate_sharp": pack_tensor(gate_sharp_f32),
            },
            "bf16": {
                "dot": pack_tensor(dots_bf16),
                "gate_smooth": pack_tensor(gate_smooth_bf16),
                "gate_sharp": pack_tensor(gate_sharp_bf16),
            },
        },
        "f3_engram_module": {
            "streams": 4,
            "hidden_size": 32,
            "engram_dim": 8,
            "lookups": lookups,
            "qk_norm_eps": 1e-6,
            "rows": pack_tensor(rows),
            "f32": run_eng(eng_f32, x_eng_f32),
            "bf16": run_eng(eng_bf16, x_eng_bf16),
        },
        "f4_in_out_weight_convention": {
            "in_dim": 16,
            "out_dim": 24,
            "f32": {
                "x": pack_tensor(x_lin_f32),
                "w_checkpoint_in_out": pack_tensor(w_in_out_f32),
                "w_tessera_out_in": pack_tensor(w_in_out_f32.T.contiguous()),
                "y": pack_tensor(y_lin_f32),
            },
            "bf16": {
                "x": pack_tensor(x_lin_bf16),
                "w_checkpoint_in_out": pack_tensor(w_in_out_bf16),
                "w_tessera_out_in": pack_tensor(w_in_out_bf16.T.contiguous()),
                "y": pack_tensor(y_lin_bf16),
            },
        },
    }


def main() -> None:
    assert not torch.cuda.is_available(), "Must run CPU-only (0 GPUs)"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg_mod, num_mod, mdl_mod = load_river1_modules()

    outputs = {
        "primitive_a_projected_mla_ssmax.json": gen_primitive_a(cfg_mod, num_mod, mdl_mod),
        "primitive_b_xsa_and_gate.json": gen_primitive_b(cfg_mod, num_mod, mdl_mod),
        "primitive_c_short_conv.json": gen_primitive_c(mdl_mod),
        "primitive_d_gated_rmsnorm.json": gen_primitive_d(mdl_mod),
        "primitive_e_partial_adjacent_rope.json": gen_primitive_e(mdl_mod),
        "primitive_f_engram_and_layout.json": gen_primitive_f(cfg_mod, num_mod, mdl_mod),
    }

    manifest = {
        "generator": "generate_vectors.py",
        "device": "cpu",
        "torch_version": torch.__version__,
        "source_commit": "89ec1a28776df17cd27a4289a83b4ff00e93e298",
        "files": {},
    }
    for fname, payload in outputs.items():
        path = OUT_DIR / fname
        text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
        path.write_text(text)
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        manifest["files"][fname] = {"bytes": len(text), "sha256": sha}
        print(f"Wrote {fname} ({len(text):,} bytes, sha256={sha[:16]}...)")

    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
