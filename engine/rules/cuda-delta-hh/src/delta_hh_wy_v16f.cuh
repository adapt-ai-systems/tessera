// Compact 16-column single-pass Householder WY prefill kernel.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

namespace {

constexpr u32 HH_FV16_TILE = 16u;
constexpr u32 HH_FV16_NT = 2u;

struct alignas(128) FusedSmem64V16 {
    union {
        u32 buf_k[HH_CHUNK][HH_STRIDE_K];
        float T_mat[HH_CHUNK][HH_CHUNK];
        struct {
            u32 buf_q[HH_MAX_TOKS_CAP][HH_STRIDE_K];
            u32 buf_s[2][HH_FV16_TILE][HH_STRIDE_K];
        } qs;
    } slot[2];
    u32 tok_step[HH_CHUNK];
    float g_hi[32];
    float g_lo[32];
    float exp_g[32];
    float exp_last[32];
    float beta[HH_CHUNK];
    union {
        struct {
            float cq[HH_MAX_TOKS_CAP][HH_CHUNK];
            float rv[HH_CHUNK][HH_FV16_TILE];
            u32 u_hilo[2][HH_FV16_TILE][HH_STRIDE_U64];
        } w;
        SeqSmem64T<HH_FV16_TILE> seq;
    } u;
};
static_assert(sizeof(FusedSmem64V16) == 48128u, "FusedSmem64V16 size");

TESSERA_FN u32 hh_sw64_tf(u32 r, u32 c) {
    return hh_sw64_inv<true>(r, c);
}

TESSERA_FN u32 hh_sw16_v(u32 r, u32 c) {
    return c ^ (((r >> 1u) & 1u) << 3u);
}

TESSERA_FN u32 hh_to_tf32(float x) {
    u32 r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

TESSERA_FN void hh_mma_tf32(float d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Knuth TwoSum accumulation avoiding FP64 on consumer SM12x.
TESSERA_FN void hh_twosum_add(float& ah, float& al, float bh, float bl) {
    float s = __fadd_rn(ah, bh);
    float v = __fsub_rn(s, ah);
    float e = __fadd_rn(__fsub_rn(ah, __fsub_rn(s, v)), __fsub_rn(bh, v));
    float t = __fadd_rn(__fadd_rn(al, bl), e);
    ah = __fadd_rn(s, t);
    al = __fsub_rn(t, __fsub_rn(ah, s));
}

TESSERA_FN float hh_decay_pair(const FusedSmem64V16& sm, u32 tr, u32 tc) {
    if (tc > tr) return 0.0f;
    float d = __fadd_rn(__fsub_rn(sm.g_hi[tr], sm.g_hi[tc]), __fsub_rn(sm.g_lo[tr], sm.g_lo[tc]));
    return __expf(d);
}

TESSERA_FN bool hh_scan_decay_f32(
    FusedSmem64V16& sm, const u32* row_idx, const float* decay, const float* rate,
    u32 heads, u32 head, u32 cnt, u32 hh, u32 L, bool bf_d, bool bf_b, u32 warp, u32 lane) {
    bool bad = false;
    if (warp == 0u) {
        float gv = 0.0f;
        if (lane < cnt) {
            u64 rh = u64(__ldg(&row_idx[lane])) * u64(heads) + u64(head);
            float raw_g = hh_ld1(decay, rh, bf_d);
            if (!(raw_g <= 0.0f && isfinite(raw_g))) bad = true;
            gv = fmaxf(fminf(raw_g, 0.0f), -104.0f);
        }
        float sh = gv, sl = 0.0f;
#pragma unroll
        for (u32 off = 1u; off < 32u; off <<= 1u) {
            float uh = __shfl_up_sync(0xFFFFFFFFu, sh, off);
            float ul = __shfl_up_sync(0xFFFFFFFFu, sl, off);
            if (lane >= off) hh_twosum_add(sh, sl, uh, ul);
        }
        float lh = __shfl_sync(0xFFFFFFFFu, sh, cnt - 1u);
        float ll = __shfl_sync(0xFFFFFFFFu, sl, cnt - 1u);
        float gh = (lane < cnt) ? sh : 0.0f;
        float gl = (lane < cnt) ? sl : 0.0f;
        float eg = (lane < cnt) ? __expf(__fadd_rn(gh, gl)) : 0.0f;
        float el = (lane < cnt) ? __expf(__fadd_rn(__fsub_rn(lh, gh), __fsub_rn(ll, gl))) : 0.0f;
        sm.g_hi[lane] = gh;
        sm.g_lo[lane] = gl;
        sm.exp_g[lane] = eg;
        sm.exp_last[lane] = el;
        if (!(fabsf(eg) <= 64.0f && fabsf(el) <= 64.0f)) bad = true;
    }
    if (warp < 2u) {
        u32 idx = (warp << 5u) + lane;
        float bv = 0.0f;
        if (idx < L) {
            u32 ts = sm.tok_step[idx], tk = ts >> 8u, m = ts & 255u;
            u64 b_idx = (u64(__ldg(&row_idx[tk])) * u64(heads) + u64(head)) * u64(hh) + u64(m);
            bv = hh_ld1(rate, b_idx, bf_b);
            if (!(fabsf(bv) <= 16.0f)) bad = true;
        }
        sm.beta[idx] = bv;
    }
    return bad;
}

template <u32 STRIDE>
TESSERA_FN void hh_store_planes2(
    u32 (*hi)[STRIDE], u32 (*lo)[STRIDE], u32 col, u32 pair, float a, float b) {
    u32 h = hh_pack_bf16(a, b);
    float ra = a - prim::from_bf16(u16(h));
    float rb = b - prim::from_bf16(u16(h >> 16u));
    u32 l = hh_pack_bf16(ra, rb);
    u32 sw = hh_sw64(col, pair);
    hi[col][sw] = hh_transpose(h);
    lo[col][sw] = hh_transpose(l);
}

TESSERA_FN bool hh_pack_s_2pl(
    u32 dst[2][HH_FV16_TILE][HH_STRIDE_K], const float s_reg[HH_FV16_NT][4],
    u32 warp, u32 g, u32 t) {
    bool bad = false;
#pragma unroll
    for (u32 ni = 0u; ni < HH_FV16_NT; ni++) {
#pragma unroll
        for (u32 half = 0u; half < 2u; half++) {
            float a = s_reg[ni][half << 1u];
            float b = s_reg[ni][(half << 1u) + 1u];
            if (!(fabsf(a) <= HH_LIMIT && fabsf(b) <= HH_LIMIT)) bad = true;
            hh_store_planes2(dst[0], dst[1], ni * 8u + g, warp * 8u + half * 4u + t, a, b);
        }
    }
    return bad;
}

TESSERA_FN void hh_write_cq_tf(
    FusedSmem64V16& sm, u32 qm, u32 nb, u32 cnt, u32 L, u32 g, u32 t,
    const float qk[2][4], bool active, bool& bad) {
    u32 r0 = qm + g, r1 = r0 + 8u;
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 c0 = nb + (ni << 3u) + (t << 1u), c1 = c0 + 1u;
        float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
        if (active) {
            u32 tc0 = sm.tok_step[c0] >> 8u, tc1 = sm.tok_step[c1] >> 8u;
            if (r0 < cnt) {
                if (c0 < L && tc0 <= r0) p00 = hh_decay_pair(sm, r0, tc0) * qk[ni][0];
                if (c1 < L && tc1 <= r0) p01 = hh_decay_pair(sm, r0, tc1) * qk[ni][1];
            }
            if (r1 < cnt) {
                if (c0 < L && tc0 <= r1) p10 = hh_decay_pair(sm, r1, tc0) * qk[ni][2];
                if (c1 < L && tc1 <= r1) p11 = hh_decay_pair(sm, r1, tc1) * qk[ni][3];
            }
            if (!(fabsf(p00) <= 16.0f && fabsf(p01) <= 16.0f &&
                  fabsf(p10) <= 16.0f && fabsf(p11) <= 16.0f)) {
                bad = true;
            }
        }
        sm.u.w.cq[r0][hh_sw64_tf(r0, c0)] = p00;
        sm.u.w.cq[r0][hh_sw64_tf(r0, c1)] = p01;
        if (r1 < HH_MAX_TOKS_CAP) {
            sm.u.w.cq[r1][hh_sw64_tf(r1, c0)] = p10;
            sm.u.w.cq[r1][hh_sw64_tf(r1, c1)] = p11;
        }
    }
}

TESSERA_FN void hh_write_l_tf(
    float (&L_mat)[HH_CHUNK][HH_CHUNK], const FusedSmem64V16& sm,
    u32 mb, u32 nb, u32 L, u32 g, u32 t, const float kk[2][4], bool& bad) {
    prep_write_l_fn<true>(
        L_mat, [&](u32 tr, u32 tc) { return hh_decay_pair(sm, tr, tc); },
        sm.tok_step, sm.beta, mb, nb, L, g, t, kk, bad);
}

// Warp-local 16x16 diagonal block inversion avoiding CTA barriers.
TESSERA_FN void hh_invert_diag16_tf(
    float (&T)[HH_CHUNK][HH_CHUNK], u32 L, u32 warp, u32 lane, bool& bad) {
    if (warp >= 4u) return;
    u32 cb = warp << 4u;
    if (cb >= L) return;
    if (lane < 16u) {
        u32 half = lane >> 3u, sub = lane & 7u;
        u32 b8 = cb + (half << 3u);
        if (b8 < L) {
            u32 mask = (half == 0u) ? 0x00FFu : 0xFF00u;
            u32 src_off = half << 3u;
            u32 col = b8 + sub;
#pragma unroll 1
            for (u32 row = b8; row < b8 + 8u; ++row) {
                float a = T[row][hh_sw64_tf(row, col)];
                float sum = a;
                for (u32 k = b8 + 1u; k < row; ++k) {
                    float coef = __shfl_sync(mask, a, src_off + (k - b8));
                    if (k > col) sum = fmaf(coef, T[k][hh_sw64_tf(k, col)], sum);
                }
                if (col <= row) {
                    float v = (col == row) ? 1.0f : -sum;
                    T[row][hh_sw64_tf(row, col)] = v;
                    if (row < L && !(fabsf(v) <= 16.0f)) bad = true;
                }
                __syncwarp(mask);
            }
        }
    }
    __syncwarp();
    u32 rb = cb + 8u;
    if (rb >= L) return;
    {
        u32 lr = lane >> 2u, lc0 = (lane & 3u) << 1u;
        float z0 = 0.0f, z1 = 0.0f;
        for (u32 kk = 0u; kk <= lr; ++kk) {
            float a = T[rb + lr][hh_sw64_tf(rb + lr, rb + kk)];
            u32 rkk = rb + kk;
            z0 = fmaf(a, T[rkk][hh_sw64_tf(rkk, cb + lc0)], z0);
            z1 = fmaf(a, T[rkk][hh_sw64_tf(rkk, cb + lc0 + 1u)], z1);
        }
        T[cb + lr][hh_sw64_tf(cb + lr, rb + lc0)] = -z0;
        T[cb + lr][hh_sw64_tf(cb + lr, rb + lc0 + 1u)] = -z1;
    }
    __syncwarp();
    {
        u32 lc = lane & 7u, lr0 = (lane >> 3u) << 1u;
        float t0 = 0.0f, t1 = 0.0f;
        for (u32 kk = lc; kk < 8u; ++kk) {
            float b = T[cb + kk][hh_sw64_tf(cb + kk, cb + lc)];
            t0 = fmaf(T[cb + lr0][hh_sw64_tf(cb + lr0, rb + kk)], b, t0);
            t1 = fmaf(T[cb + lr0 + 1u][hh_sw64_tf(cb + lr0 + 1u, rb + kk)], b, t1);
        }
        T[rb + lr0][hh_sw64_tf(rb + lr0, cb + lc)] = t0;
        T[rb + lr0 + 1u][hh_sw64_tf(rb + lr0 + 1u, cb + lc)] = t1;
        if (rb + lr0 < L && !(fabsf(t0) <= 16.0f)) bad = true;
        if (rb + lr0 + 1u < L && !(fabsf(t1) <= 16.0f)) bad = true;
    }
}

TESSERA_FN bool hh_invert_fast_tf(
    float (&T)[HH_CHUNK][HH_CHUNK], u32 L, u32 tid, u32 warp, u32 lane) {
    bool bad = false;
    hh_invert_diag16_tf(T, L, warp, lane, bad);
    if (L <= 16u) return __syncthreads_or(bad ? 1 : 0) != 0;
    __syncthreads();
    hh_invert_merge<16u, 2u, true, true, false>(T, L, tid, &bad);
    if (L <= 32u) return __syncthreads_or(bad ? 1 : 0) != 0;
    __syncthreads();
    hh_invert_merge<32u, 4u, true, true, false>(T, L, tid, &bad);
    return __syncthreads_or(bad ? 1 : 0) != 0;
}

// Single-pass TF32 lower-triangular U = T @ rhs.
TESSERA_FN void hh_tf32_t_rhs_v16(
    float u_reg[4], const float (&T)[HH_CHUNK][HH_CHUNK],
    const float (&rhs)[HH_CHUNK][HH_FV16_TILE], u32 wm, u32 wn, u32 g, u32 t, u32 L) {
    u32 mb = wm << 4u, nb = wn << 3u;
    if (mb >= L) return;
    u32 a_r0 = mb + g, a_r1 = a_r0 + 8u, b_col = nb + g;
    u32 k_steps = (wm << 1u) + 2u;
#pragma unroll 1
    for (u32 ks = 0u; ks < k_steps; ks++) {
        u32 kb = ks << 3u, k0 = kb + t, k1 = k0 + 4u;
        float af0, af1, af2, af3;
        if (kb < mb) {
            af0 = T[a_r0][hh_sw64_tf(a_r0, k0)];
            af1 = T[a_r1][hh_sw64_tf(a_r1, k0)];
            af2 = T[a_r0][hh_sw64_tf(a_r0, k1)];
            af3 = T[a_r1][hh_sw64_tf(a_r1, k1)];
        } else if (kb == mb) {
            af0 = (k0 <= a_r0) ? T[a_r0][hh_sw64_tf(a_r0, k0)] : 0.0f;
            af1 = T[a_r1][hh_sw64_tf(a_r1, k0)];
            af2 = (k1 <= a_r0) ? T[a_r0][hh_sw64_tf(a_r0, k1)] : 0.0f;
            af3 = T[a_r1][hh_sw64_tf(a_r1, k1)];
        } else {
            af0 = 0.0f;
            af1 = (k0 <= a_r1) ? T[a_r1][hh_sw64_tf(a_r1, k0)] : 0.0f;
            af2 = 0.0f;
            af3 = (k1 <= a_r1) ? T[a_r1][hh_sw64_tf(a_r1, k1)] : 0.0f;
        }
        u32 fa[4] = {hh_to_tf32(af0), hh_to_tf32(af1), hh_to_tf32(af2), hh_to_tf32(af3)};
        u32 fb[2] = {
            hh_to_tf32(rhs[k0][hh_sw16_v(k0, b_col)]),
            hh_to_tf32(rhs[k1][hh_sw16_v(k1, b_col)]),
        };
        hh_mma_tf32(u_reg, fa, fb);
    }
}

// Single-pass TF32 causal accumulation pq_reg += Cq @ U.
TESSERA_FN bool hh_tf32_cq_u_v16(
    float pq_reg[4], const float (&cq)[HH_MAX_TOKS_CAP][HH_CHUNK],
    const float (&u_sm)[HH_CHUNK][HH_FV16_TILE],
    u32 wm, u32 wn, u32 g, u32 t, u32 cnt, u32 hh, u32 v_base, u32 width) {
    u32 mb = wm << 4u, nb = wn << 3u;
    if (mb >= cnt) return false;
    u32 a_r0 = mb + g, a_r1 = a_r0 + 8u, b_col = nb + g;
    u32 max_tok = (mb + 16u < cnt) ? (mb + 16u) : cnt;
    u32 k_steps = (max_tok * hh + 7u) >> 3u;
    bool has_r1 = (mb == 0u);
#pragma unroll 1
    for (u32 ks = 0u; ks < k_steps; ks++) {
        u32 kb = ks << 3u, k0 = kb + t, k1 = k0 + 4u;
        float af0 = cq[a_r0][hh_sw64_tf(a_r0, k0)];
        float af1 = has_r1 ? cq[a_r1][hh_sw64_tf(a_r1, k0)] : 0.0f;
        float af2 = cq[a_r0][hh_sw64_tf(a_r0, k1)];
        float af3 = has_r1 ? cq[a_r1][hh_sw64_tf(a_r1, k1)] : 0.0f;
        u32 fa[4] = {hh_to_tf32(af0), hh_to_tf32(af1), hh_to_tf32(af2), hh_to_tf32(af3)};
        u32 fb[2] = {
            hh_to_tf32(u_sm[k0][hh_sw16_v(k0, b_col)]),
            hh_to_tf32(u_sm[k1][hh_sw16_v(k1, b_col)]),
        };
        hh_mma_tf32(pq_reg, fa, fb);
    }
    u32 vc = nb + (t << 1u);
    bool c0 = (v_base + vc < width), c1 = (v_base + vc + 1u < width);
    bool bad = false;
    if (a_r0 < cnt && c0) {
        if (!(fabsf(pq_reg[0]) <= HH_LIMIT)) bad = true;
        if (c1 && !(fabsf(pq_reg[1]) <= HH_LIMIT)) bad = true;
    }
    if (a_r1 < cnt && c0) {
        if (!(fabsf(pq_reg[2]) <= HH_LIMIT)) bad = true;
        if (c1 && !(fabsf(pq_reg[3]) <= HH_LIMIT)) bad = true;
    }
    return bad;
}

TESSERA_FN bool hh_rhs_store_v16(
    FusedSmem64V16& sm, const float pk[4], float2 v0, float2 v1,
    u32 r0, u32 vc, u32 ts_r01, u32 L, bool v_in0, bool v_in1,
    float bv[4], u32& proj_exp) {
    float rhs_v[4];
    bool bad = hh_eval_rhs(
        sm.beta, sm.exp_g, pk, v0, v1, r0, ts_r01, L, v_in0, v_in1, rhs_v, bv, proj_exp);
    *reinterpret_cast<float2*>(&sm.u.w.rv[r0][hh_sw16_v(r0, vc)]) = make_float2(rhs_v[0], rhs_v[1]);
    *reinterpret_cast<float2*>(&sm.u.w.rv[r0 + 8u][hh_sw16_v(r0 + 8u, vc)]) =
        make_float2(rhs_v[2], rhs_v[3]);
    return bad;
}

TESSERA_FN bool hh_pack_u_2pl_v16(
    FusedSmem64V16& sm, const float u_reg[4], const float bv[4], u32 proj_exp,
    u32 r0, u32 wn, u32 g, u32 t, u32 ts_r01, u32 L, bool v_in0, bool v_in1) {
    bool bad_u = false;
    u32 col_p = (wn << 3u) + g;
#pragma unroll
    for (u32 half = 0u; half < 2u; half++) {
        u32 rr = r0 + (half << 3u);
        float u0 = (rr < L) ? ((half == 0u) ? u_reg[0] : u_reg[2]) : 0.0f;
        float u1 = (rr < L) ? ((half == 0u) ? u_reg[1] : u_reg[3]) : 0.0f;
        if (rr < L && v_in0) {
            float bvx = (half == 0u) ? bv[0] : bv[2];
            float bvy = (half == 0u) ? bv[1] : bv[3];
            if (hh_u_bad(proj_exp, half << 1u, u0, fabsf(u0), bvx)) bad_u = true;
            if (v_in1 && hh_u_bad(proj_exp, (half << 1u) | 1u, u1, fabsf(u1), bvy)) {
                bad_u = true;
            }
        }
        u32 tk = ((half == 0u) ? (ts_r01 >> 8u) : (ts_r01 >> 24u)) & 255u;
        float ee = (rr < L) ? sm.exp_last[tk] : 0.0f;
        hh_store_planes2(
            sm.u.w.u_hilo[0], sm.u.w.u_hilo[1], col_p,
            (rr >> 3u) * 4u + t, u0 * ee, u1 * ee);
    }
    return bad_u;
}

}  // namespace

// Compact 16-column single-pass Householder WY prefill.
extern "C" __global__ __launch_bounds__(CDH_WY_THREADS, CDH_WY_GROUPS) void cuda_delta_hh_wy_fused_v16(
    HH_FUSED_SIG) {
    u32 v_base = blockIdx.x * HH_FV16_TILE, tid = threadIdx.x;
    u32 warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;

    __shared__ FusedSmem64V16 sm;

    HhFusedCtx ctx;
    float s_reg[HH_FV16_NT][4];
    if (!hh_fused_enter<HH_FV16_TILE, HH_FV16_NT>(
            sm.u.seq, sm.tok_step, s_reg, HH_FUSED_ARGS,
            v_base, 0u, warp, tid, warp, g, t, ctx)) {
        return;
    }

    const HhFusedIo cfg = ctx.cfg;
    while (const SlimChunkDesc64* dp = hh_fused_next_chunk<HH_FV16_TILE, HH_FV16_NT>(
               ctx, s_reg, out, heads, width, v_base, tid)) {
        const SlimChunkDesc64& desc = *dp;
        u32 cnt = desc.cnt, L = cnt * cfg.hh, stage = ctx.fl & 1u, other = stage ^ 1u;
        bool use_seq = (cnt <= 1u) || cfg.scale_bad, prefetch_next = false;
        float pq_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f}, bv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        u32 proj_exp = 0u;

        if (!use_seq) {
            auto& buf_k = sm.slot[stage].buf_k;
            auto& buf_q = sm.slot[other].qs.buf_q;
            if ((ctx.fl & 2u) == 0u && cfg.k_u4) {
                rec_issue_k_async(buf_k, desc.row_idx, ctx.k_step_pack, k, kv_heads, ctx.kh, cfg.hh, L, tid);
            }
            if (cfg.q_u4) rec_issue_q_async(buf_q, desc.row_idx, q, kv_heads, ctx.kh, cnt, tid);
            bool bad = hh_scan_decay_f32(
                sm, desc.row_idx, decay, rate, heads, ctx.head, cnt, cfg.hh, L, cfg.bf_d, cfg.bf_b, warp, lane);
            bad |= hh_pack_s_2pl(sm.slot[other].qs.buf_s, s_reg, warp, g, t);
            if ((!cfg.k_u4 && (ctx.fl & 2u) == 0u) || !cfg.q_u4) {
                bad |= hh_load_qk_sync(
                    buf_k, buf_q, desc.row_idx, sm.tok_step,
                    q, k, kv_heads, ctx.kh, cnt, cfg.hh, L, cfg.bf_q, cfg.bf_k,
                    !cfg.k_u4 && (ctx.fl & 2u) == 0u, !cfg.q_u4, tid);
            }
            if (cfg.k_u4 || cfg.q_u4) {
                hh_cp_async_wait<0>();
                bad |= hh_check_qk_async(buf_k, buf_q, cnt, L, cfg.k_u4, cfg.q_u4, tid);
            }
            if (__syncthreads_or(bad ? 1 : 0) != 0) use_seq = true;
        }

        if (!use_seq) {
            float2 v0, v1;
            hh_load_v_pair<true>(
                v, desc.row_idx, ctx.ts_r01, heads, ctx.head, cfg.hh, width,
                ctx.r0, v_base + ctx.vc, L, cfg.bf_v, v0, v1);

            u32 a_k = hh_smem_addr(&sm.slot[stage].buf_k[0][0]);
            u32 a_q = hh_smem_addr(&sm.slot[other].qs.buf_q[0][0]);
            float pk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            hh_gemm_kq_s<3, true>(
                pk, pq_reg, a_k, a_q,
                hh_smem_addr(&sm.slot[other].qs.buf_s[0][0][0]),
                hh_smem_addr(&sm.slot[other].qs.buf_s[1][0][0]),
                0u, ctx.wm << 4u, ctx.wm << 4u, ctx.wn << 3u, warp, lane);
            if (warp < 4u) {
                float e0 = sm.exp_g[ctx.r0], e1 = sm.exp_g[ctx.r0 + 8u];
                pq_reg[0] *= e0; pq_reg[1] *= e0;
                pq_reg[2] *= e1; pq_reg[3] *= e1;
            }
            bool bad = hh_rhs_store_v16(
                sm, pk, v0, v1, ctx.r0, ctx.vc, ctx.ts_r01, L,
                v_base + ctx.vc < width, v_base + ctx.vc + 1u < width, bv, proj_exp);

            // Compute Q@K^T into sm.u.w.cq before K@K^T.
            {
                float qk[2][4] = {{0.0f}}, qk_z[2][4];
                u32 qm = (warp & 4u) << 2u, q_nb = (warp & 3u) << 4u;
                bool has_qk = (qm < cnt) && (q_nb < L) && (q_nb < (qm + 16u) * cfg.hh);
                if (has_qk) hh_gemm_ab_k128<false, true>(qk, qk_z, a_q, 0u, a_k, qm, 0u, q_nb);
                hh_write_cq_tf(sm, qm, q_nb, cnt, L, g, t, qk, has_qk, bad);
            }

            float c0[2][4] = {{0.0f}}, c1[2][4] = {{0.0f}};
            u32 mb0 = 0u, nb0 = 0u;
            bool dual_k = (warp == 2u || warp == 3u);
            if (dual_k) {
                mb0 = (warp == 3u) ? 0u : 32u;
                hh_gemm_ab_k128<true, false>(c0, c1, a_k, a_k, a_k, mb0, mb0 + 16u, 0u);
            } else {
                // Non-dual lower-triangle K@K^T block assignment.
                mb0 = ((0xFB09u >> (warp << 1u)) & 3u) << 4u;
                nb0 = ((0xE905u >> (warp << 1u)) & 3u) << 4u;
                hh_gemm_ab_k128<false, false>(c0, c1, a_k, 0u, a_k, mb0, 0u, nb0);
            }
            __syncthreads();
            if (dual_k) {
                hh_write_l_tf(sm.slot[other].T_mat, sm, mb0, 0u, L, g, t, c0, bad);
                hh_write_l_tf(sm.slot[other].T_mat, sm, mb0 + 16u, 0u, L, g, t, c1, bad);
            } else {
                hh_write_l_tf(sm.slot[other].T_mat, sm, mb0, nb0, L, g, t, c0, bad);
            }
            if (__syncthreads_or(bad ? 1 : 0) != 0) use_seq = true;
        }

        if (!use_seq && hh_invert_fast_tf(sm.slot[other].T_mat, L, tid, warp, lane)) {
            use_seq = true;
        }

        if (!use_seq) {
            float u_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            hh_tf32_t_rhs_v16(u_reg, sm.slot[other].T_mat, sm.u.w.rv, ctx.wm, ctx.wn, g, t, L);
            bool bad_u = hh_pack_u_2pl_v16(
                sm, u_reg, bv, proj_exp, ctx.r0, ctx.wn, g, t, ctx.ts_r01, L,
                v_base + ctx.vc < width, v_base + ctx.vc + 1u < width);
            if (__syncthreads_or(bad_u ? 1 : 0) != 0) {
                use_seq = true;
            } else {
                prefetch_next = hh_can_prefetch(ctx.descs, ctx.cid, cfg.k_u4);
                if (prefetch_next) {
                    const SlimChunkDesc64& nd = ctx.descs[ctx.cid];
                    rec_issue_k_async(
                        sm.slot[other].buf_k, nd.row_idx, ctx.k_step_pack,
                        k, kv_heads, ctx.kh, cfg.hh, nd.cnt * cfg.hh, tid);
                }
                float u00 = (ctx.r0 < L) ? u_reg[0] : 0.0f;
                float u01 = (ctx.r0 < L) ? u_reg[1] : 0.0f;
                float u10 = (ctx.r0 + 8u < L) ? u_reg[2] : 0.0f;
                float u11 = (ctx.r0 + 8u < L) ? u_reg[3] : 0.0f;
                *reinterpret_cast<float2*>(&sm.u.w.rv[ctx.r0][hh_sw16_v(ctx.r0, ctx.vc)]) = make_float2(u00, u01);
                *reinterpret_cast<float2*>(&sm.u.w.rv[ctx.r0 + 8u][hh_sw16_v(ctx.r0 + 8u, ctx.vc)]) = make_float2(u10, u11);
                __syncthreads();

                bool bad_o = (warp < 4u) && hh_tf32_cq_u_v16(
                    pq_reg, sm.u.w.cq, sm.u.w.rv, ctx.wm, ctx.wn, g, t, cnt, cfg.hh, v_base, width);
                if (__syncthreads_or(bad_o ? 1 : 0) != 0) use_seq = true;
            }
        }

        hh_fused_commit_chunk<HH_FV16_TILE, HH_FV16_NT, true, true>(
            sm.u.seq, ctx, s_reg, desc, desc.row_idx, pq_reg, sm.exp_g,
            hh_smem_addr(&sm.slot[stage].buf_k[0][0]),
            hh_smem_addr(&sm.u.w.u_hilo[0][0][0]),
            hh_smem_addr(&sm.u.w.u_hilo[1][0][0]), 0u,
            q, k, v, decay, rate, out, scale, heads, kv_heads, width, v_base,
            use_seq, prefetch_next, tid, warp, warp, lane, g, t);
    }

    hh_fused_exit<HH_FV16_TILE, HH_FV16_NT>(ctx, s_reg, keep, width, v_base, warp, g, t, store);
}

#endif
