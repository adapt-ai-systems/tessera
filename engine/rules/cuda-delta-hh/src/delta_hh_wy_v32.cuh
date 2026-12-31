// Fused 32-column single-pass Householder WY prefill kernel.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

namespace {

constexpr u32 HH_V32_TILE = 32u;
constexpr u32 HH_V32_NT = 2u;
constexpr u32 HH_V32_THREADS = 512u;

struct alignas(128) FusedSmem64V32 {
    u32 buf_k[2][HH_CHUNK][HH_STRIDE_K];
    u32 row_idx[HH_MAX_TOKS_CAP];
    u32 tok_step[HH_CHUNK];
    double g_tok[32];
    float exp_g[32];
    float exp_last[32];
    float beta[HH_CHUNK];
    u32 pad_meta[8];
    union {
        struct {
            u32 buf_q[HH_MAX_TOKS_CAP][HH_STRIDE_K];
            union {
                struct {
                    u32 buf_s[3][HH_V32_TILE][HH_STRIDE_K];
                    float qs_part[8][32][4];
                } p1;
                struct {
                    float rhs[HH_CHUNK][HH_V32_TILE];
                    float T_mat[HH_CHUNK][HH_CHUNK];
                    float decay_mat[HH_MAX_TOKS_CAP][32];
                } prep;
            } sub;
        } s1;
        struct {
            float cq[HH_MAX_TOKS_CAP][HH_CHUNK];
            union {
                struct {
                    float rhs[HH_CHUNK][HH_V32_TILE];
                    float T_mat[HH_CHUNK][HH_CHUNK];
                } p2;
                struct {
                    u32 u_hilo[3][HH_V32_TILE][HH_STRIDE_U64];
                    float u_f32[HH_CHUNK][HH_V32_TILE];
                    union {
                        float u_peak[HH_CHUNK][HH_V32_TILE];
                        struct {
                            float cq_o[HH_MAX_TOKS_CAP][HH_V32_TILE];
                            float cq_p[HH_MAX_TOKS_CAP][HH_V32_TILE];
                        } o;
                    } tmp;
                } p34;
            } sub;
        } s234;
        SeqSmem64T<HH_V32_TILE> seq;
    } w;
};
static_assert(sizeof(FusedSmem64V32) == 68736u, "FusedSmem64V32 size");

TESSERA_FN void hh_write_cq_v32(
    float (&cq)[HH_MAX_TOKS_CAP][HH_CHUNK], const float (&dmat)[HH_MAX_TOKS_CAP][32],
    const u32 (&tok_step)[HH_CHUNK], u32 qm, u32 nb, u32 cnt, u32 L, u32 g, u32 t,
    const float qk[2][4], bool& bad) {
    u32 r0 = qm + g, r1 = r0 + 8u;
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 c0 = nb + (ni << 3u) + (t << 1u), c1 = c0 + 1u;
        u32 tc0 = tok_step[c0] >> 8u, tc1 = tok_step[c1] >> 8u;
        float p00 = (r0 < cnt && c0 < L && tc0 <= r0) ? (dmat[r0][tc0] * qk[ni][0]) : 0.0f;
        float p01 = (r0 < cnt && c1 < L && tc1 <= r0) ? (dmat[r0][tc1] * qk[ni][1]) : 0.0f;
        float p10 = (r1 < cnt && c0 < L && tc0 <= r1) ? (dmat[r1][tc0] * qk[ni][2]) : 0.0f;
        float p11 = (r1 < cnt && c1 < L && tc1 <= r1) ? (dmat[r1][tc1] * qk[ni][3]) : 0.0f;
        if (!(fabsf(p00) <= 16.0f && fabsf(p01) <= 16.0f &&
              fabsf(p10) <= 16.0f && fabsf(p11) <= 16.0f)) {
            bad = true;
        }
        if (r0 < cnt) { cq[r0][c0] = p00; cq[r0][c1] = p01; }
        if (r1 < cnt) { cq[r1][c0] = p10; cq[r1][c1] = p11; }
    }
}

TESSERA_FN bool hh_invert_check_512(
    float (&L)[HH_CHUNK][HH_CHUNK], u32 cnt, u32 tid, u32 warp, u32 lane) {
    hh_invert_64x64<true>(L, cnt, tid, warp, lane);
    bool bad = false;
#pragma unroll 1
    for (u32 idx = tid; idx < cnt * HH_CHUNK; idx += HH_V32_THREADS) {
        u32 r = idx >> 6u, c = idx & 63u;
        if (c <= r && !(fabsf(L[r][hh_sw64_f(r, c)]) <= 16.0f)) bad = true;
    }
    return bad;
}

}  // namespace

// Fused 32-column single-pass Householder WY recurrence.
extern "C" __global__ __launch_bounds__(HH_V32_THREADS, CDH_WY_GROUPS) void cuda_delta_hh_wy_fused_v32(
    HH_FUSED_SIG) {
    u32 v_base = blockIdx.x * HH_V32_TILE;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 kw = warp & 7u, vw = warp >> 3u;

    extern __shared__ __align__(128) u8 sm_raw[];
    FusedSmem64V32& sm = *reinterpret_cast<FusedSmem64V32*>(sm_raw);

    HhFusedCtx ctx;
    float s_reg[HH_V32_NT][4];
    if (!hh_fused_enter<HH_V32_TILE, HH_V32_NT>(
            sm.w.seq, sm.tok_step, s_reg, HH_FUSED_ARGS,
            v_base, vw << 4u, kw, tid, warp, g, t, ctx)) {
        return;
    }

    const HhFusedIo cfg = ctx.cfg;
    while (const SlimChunkDesc64* dp = hh_fused_next_chunk<HH_V32_TILE, HH_V32_NT>(
               ctx, s_reg, out, heads, width, v_base, tid)) {
        const SlimChunkDesc64& desc = *dp;
        u32 cnt = desc.cnt;
        u32 L = cnt * cfg.hh;
        bool use_seq = (cnt <= 1u) || cfg.scale_bad;
        bool prefetch_next = false;

        float pq_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float rhs_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float bv_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        u32 proj_exp = 0u;

        if (!use_seq) {
            u32 stage = ctx.fl & 1u;
            if (tid < cnt) sm.row_idx[tid] = desc.row_idx[tid];
            __syncthreads();

            if (tid < 256u) {
                if ((ctx.fl & 2u) == 0u && cfg.k_u4) {
                    rec_issue_k_async(sm.buf_k[stage], desc.row_idx, ctx.k_step_pack,
                                      k, kv_heads, ctx.kh, cfg.hh, L, tid);
                }
                if (cfg.q_u4) {
                    rec_issue_q_async(sm.w.s1.buf_q, desc.row_idx, q, kv_heads, ctx.kh, cnt, tid);
                }
            }
            bool bad = prep_scan_decay_rate(
                sm, decay, rate, heads, ctx.head, cnt, cfg.hh, L, cfg.bf_d, cfg.bf_b, warp, lane);
            if ((!cfg.k_u4 && (ctx.fl & 2u) == 0u) || !cfg.q_u4) {
                bad |= hh_load_qk_sync(
                    sm.buf_k[stage], sm.w.s1.buf_q, sm.row_idx, sm.tok_step,
                    q, k, kv_heads, ctx.kh, cnt, cfg.hh, L, cfg.bf_q, cfg.bf_k,
                    !cfg.k_u4 && (ctx.fl & 2u) == 0u, !cfg.q_u4, tid);
            }
            // Pack S into 3 BF16 planes while async copies land.
            {
                u32 v_off = vw << 4u;
#pragma unroll
                for (u32 ni = 0u; ni < HH_V32_NT; ni++) {
#pragma unroll
                    for (u32 half = 0u; half < 2u; half++) {
                        float a = s_reg[ni][half << 1u];
                        float b = s_reg[ni][(half << 1u) + 1u];
                        if (!(fabsf(a) <= HH_LIMIT && fabsf(b) <= HH_LIMIT)) bad = true;
                        hh_store_planes(
                            sm.w.s1.sub.p1.buf_s[0], sm.w.s1.sub.p1.buf_s[1],
                            sm.w.s1.sub.p1.buf_s[2],
                            v_off + ni * 8u + g, kw * 8u + half * 4u + t, a, b);
                    }
                }
            }
            if (cfg.k_u4 || cfg.q_u4) hh_cp_async_wait<0>();
            __syncthreads();
            if (cfg.k_u4 || cfg.q_u4) {
                bad |= hh_check_qk_async(
                    sm.buf_k[stage], sm.w.s1.buf_q, cnt, L, cfg.k_u4, cfg.q_u4, tid);
            }
            if (__syncthreads_or(bad ? 1 : 0) != 0) use_seq = true;
        }

        if (!use_seq) {
            u32 stage = ctx.fl & 1u;
            float2 v0, v1;
            bool v_in0 = (v_base + ctx.vc < width);
            bool v_in1 = (v_base + ctx.vc + 1u < width);
            hh_load_v_pair<false>(
                v, sm.row_idx, ctx.ts_r01, heads, ctx.head, cfg.hh, width,
                ctx.r0, v_base + ctx.vc, L, cfg.bf_v, v0, v1);

            float pk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            u32 a_k = hh_smem_addr(&sm.buf_k[stage][0][0]);
            u32 a_q = hh_smem_addr(&sm.w.s1.buf_q[0][0]);
            u32 qm_s1 = ((warp & 7u) >> 2u) << 4u;
            hh_gemm_kq_s<2>(
                pk, pq_reg, a_k, a_q,
                hh_smem_addr(&sm.w.s1.sub.p1.buf_s[0][0][0]),
                hh_smem_addr(&sm.w.s1.sub.p1.buf_s[1][0][0]),
                hh_smem_addr(&sm.w.s1.sub.p1.buf_s[2][0][0]),
                ctx.wm << 4u, qm_s1, ctx.wn << 3u, warp, lane);
            if (warp >= 8u) {
                sm.w.s1.sub.p1.qs_part[warp - 8u][lane][0] = pq_reg[0];
                sm.w.s1.sub.p1.qs_part[warp - 8u][lane][1] = pq_reg[1];
                sm.w.s1.sub.p1.qs_part[warp - 8u][lane][2] = pq_reg[2];
                sm.w.s1.sub.p1.qs_part[warp - 8u][lane][3] = pq_reg[3];
            }

            bool bad = hh_eval_rhs(
                sm.beta, sm.exp_g, pk, v0, v1, ctx.r0, ctx.ts_r01, L, v_in0, v_in1, rhs_v, bv_v, proj_exp);
            if (__syncthreads_or(bad ? 1 : 0) != 0) use_seq = true;
            if (!use_seq) {
                if (warp < 8u) {
                    u32 qr0 = qm_s1 + g, qr1 = qr0 + 8u;
                    float e0 = sm.exp_g[qr0], e1 = sm.exp_g[qr1];
                    pq_reg[0] = (pq_reg[0] + sm.w.s1.sub.p1.qs_part[warp][lane][0]) * e0;
                    pq_reg[1] = (pq_reg[1] + sm.w.s1.sub.p1.qs_part[warp][lane][1]) * e0;
                    pq_reg[2] = (pq_reg[2] + sm.w.s1.sub.p1.qs_part[warp][lane][2]) * e1;
                    pq_reg[3] = (pq_reg[3] + sm.w.s1.sub.p1.qs_part[warp][lane][3]) * e1;
                }
                // Fused prep GEMMs: 10 K@K^T + <=7 Q@K^T across 16 warps.
                float c0[2][4] = {{0.0f}}, c1[2][4] = {{0.0f}};
                u32 p_mb = 0u, p_nb = 0u;
                bool p_is_q = false, p_dual = false, p_run = false;
                if (warp < 10u) {
                    // Lower-triangle (mb, nb) packed at 2 bits per warp.
                    p_mb = ((0xFFA94u >> (warp << 1u)) & 3u) << 4u;
                    p_nb = ((0xE4910u >> (warp << 1u)) & 3u) << 4u;
                    p_run = (p_mb < L);
                    if (p_run) hh_gemm_ab_k128<false, false>(c0, c1, a_k, 0u, a_k, p_mb, 0u, p_nb);
                } else {
                    p_is_q = true;
                    if (warp == 10u) {
                        p_mb = 0u; p_nb = 0u; p_run = true;
                    } else if (warp == 11u) {
                        p_mb = 0u; p_nb = 16u;
                        p_run = (16u < L && 16u < 16u * cfg.hh);
                        p_dual = (cnt > 16u && 16u < L);
                    } else if (warp == 12u) {
                        p_mb = 0u; p_nb = 32u;
                        p_run = (32u < L && 32u < 16u * cfg.hh);
                    } else if (warp == 13u) {
                        if (cnt > 16u) { p_mb = 16u; p_nb = 0u; p_run = true; }
                        else { p_mb = 0u; p_nb = 48u; p_run = (48u < L && 48u < 16u * cfg.hh); }
                    } else if (warp == 14u) {
                        p_mb = 16u; p_nb = 32u; p_run = (cnt > 16u && 32u < L);
                    } else {
                        p_mb = 16u; p_nb = 48u; p_run = (cnt > 16u && 48u < L);
                    }
                    if (p_dual) {
                        hh_gemm_ab_k128<true, true>(c0, c1, a_q, a_q, a_k, 0u, 16u, 16u);
                    } else if (p_run) {
                        hh_gemm_ab_k128<false, true>(c0, c1, a_q, 0u, a_k, p_mb, 0u, p_nb);
                    }
                }
                __syncthreads();
                // buf_s, qs_part, and buf_q are now dead.
                *reinterpret_cast<float2*>(&sm.w.s1.sub.prep.rhs[ctx.r0][ctx.vc]) = make_float2(rhs_v[0], rhs_v[1]);
                *reinterpret_cast<float2*>(&sm.w.s1.sub.prep.rhs[ctx.r0 + 8u][ctx.vc]) = make_float2(rhs_v[2], rhs_v[3]);
                hh_build_decay_mat(sm.w.s1.sub.prep.decay_mat, sm.g_tok, cnt, tid, HH_V32_THREADS);
                __syncthreads();

                bool bad_prep = false;
                if (!p_is_q) {
                    prep_write_l_block(sm.w.s1.sub.prep.T_mat, sm.w.s1.sub.prep.decay_mat,
                                       sm.tok_step, sm.beta, p_mb, p_nb, L, g, t, c0, bad_prep);
                } else if (p_dual) {
                    hh_write_cq_v32(sm.w.s234.cq, sm.w.s1.sub.prep.decay_mat,
                                    sm.tok_step, 0u, 16u, cnt, L, g, t, c0, bad_prep);
                    hh_write_cq_v32(sm.w.s234.cq, sm.w.s1.sub.prep.decay_mat,
                                    sm.tok_step, 16u, 16u, cnt, L, g, t, c1, bad_prep);
                } else if (p_run) {
                    hh_write_cq_v32(sm.w.s234.cq, sm.w.s1.sub.prep.decay_mat,
                                    sm.tok_step, p_mb, p_nb, cnt, L, g, t, c0, bad_prep);
                }
                if (__syncthreads_or(bad_prep ? 1 : 0) != 0) use_seq = true;
            }
        }

        if (!use_seq) {
            bool bad_t = hh_invert_check_512(sm.w.s1.sub.prep.T_mat, L, tid, warp, lane);
            if (__syncthreads_or(bad_t ? 1 : 0) != 0) use_seq = true;
        }

        if (!use_seq) {
            prefetch_next = hh_can_prefetch(ctx.descs, ctx.cid, cfg.k_u4);
            if (prefetch_next && tid < 256u) {
                const SlimChunkDesc64& nd = ctx.descs[ctx.cid];
                rec_issue_k_async(sm.buf_k[(ctx.fl & 1u) ^ 1u], nd.row_idx, ctx.k_step_pack,
                                  k, kv_heads, ctx.kh, cfg.hh, nd.cnt * cfg.hh, tid);
            }
            // Phase 2: exact FP32 U = T @ rhs across 512 threads.
            u32 p_row = (warp << 1u) | (lane >> 4u);
            u32 lv = (lane & 15u) << 1u;
            u32 r_lo = p_row, r_hi = 63u - p_row;
            float ul0 = 0.0f, ul1 = 0.0f, pl0 = 0.0f, pl1 = 0.0f;
            float uh0 = 0.0f, uh1 = 0.0f, ph0 = 0.0f, ph1 = 0.0f;
            if (r_lo < L) {
#pragma unroll 4
                for (u32 c = 0u; c < r_lo; c++) {
                    float tv = sm.w.s234.sub.p2.T_mat[r_lo][hh_sw64_f(r_lo, c)];
                    float2 rv = *reinterpret_cast<const float2*>(&sm.w.s234.sub.p2.rhs[c][lv]);
                    ul0 = fmaf(tv, rv.x, ul0);
                    ul1 = fmaf(tv, rv.y, ul1);
                    float at = fabsf(tv);
                    pl0 = fmaf(at, fabsf(rv.x), pl0);
                    pl1 = fmaf(at, fabsf(rv.y), pl1);
                }
                float2 d0 = *reinterpret_cast<const float2*>(&sm.w.s234.sub.p2.rhs[r_lo][lv]);
                ul0 += d0.x; ul1 += d0.y;
                pl0 += fabsf(d0.x); pl1 += fabsf(d0.y);
            }
            if (r_hi < L) {
#pragma unroll 4
                for (u32 c = 0u; c < r_hi; c++) {
                    float tv = sm.w.s234.sub.p2.T_mat[r_hi][hh_sw64_f(r_hi, c)];
                    float2 rv = *reinterpret_cast<const float2*>(&sm.w.s234.sub.p2.rhs[c][lv]);
                    uh0 = fmaf(tv, rv.x, uh0);
                    uh1 = fmaf(tv, rv.y, uh1);
                    float at = fabsf(tv);
                    ph0 = fmaf(at, fabsf(rv.x), ph0);
                    ph1 = fmaf(at, fabsf(rv.y), ph1);
                }
                float2 d1 = *reinterpret_cast<const float2*>(&sm.w.s234.sub.p2.rhs[r_hi][lv]);
                uh0 += d1.x; uh1 += d1.y;
                ph0 += fabsf(d1.x); ph1 += fabsf(d1.y);
            }
            __syncthreads();
            *reinterpret_cast<float2*>(&sm.w.s234.sub.p34.u_f32[r_lo][lv]) = make_float2(ul0, ul1);
            *reinterpret_cast<float2*>(&sm.w.s234.sub.p34.tmp.u_peak[r_lo][lv]) = make_float2(pl0, pl1);
            *reinterpret_cast<float2*>(&sm.w.s234.sub.p34.u_f32[r_hi][lv]) = make_float2(uh0, uh1);
            *reinterpret_cast<float2*>(&sm.w.s234.sub.p34.tmp.u_peak[r_hi][lv]) = make_float2(ph0, ph1);
            __syncthreads();

            bool bad_u = hh_check_pack_u<HH_V32_TILE, false>(
                sm.w.s234.sub.p34.u_f32, sm.w.s234.sub.p34.tmp.u_peak, sm.w.s234.sub.p34.u_hilo,
                sm.exp_last, ctx.r0, ctx.vc, (ctx.wn << 3u) + g, t, ctx.ts_r01, proj_exp,
                bv_v[0], bv_v[1], bv_v[2], bv_v[3], L,
                v_base + ctx.vc < width, v_base + ctx.vc + 1u < width);
            if (__syncthreads_or(bad_u ? 1 : 0) != 0) use_seq = true;
        }

        if (!use_seq) {
            // Phase 3: exact FP32 Cq @ U across 512 threads.
            u32 r_a = warp, r_b = cnt - 1u - warp;
            bool has_a = r_a < cnt;
            bool has_b = (cnt > 16u) && (warp < cnt - 16u);
            float oa = 0.0f, pa = 0.0f, ob = 0.0f, pb = 0.0f;
            if (has_a) {
                u32 lim = (r_a + 1u) * cfg.hh;
#pragma unroll 4
                for (u32 c = 0u; c < lim; c++) {
                    float cv = sm.w.s234.cq[r_a][c];
                    float uv = sm.w.s234.sub.p34.u_f32[c][lane];
                    oa = fmaf(cv, uv, oa);
                    pa = fmaf(fabsf(cv), fabsf(uv), pa);
                }
                sm.w.s234.sub.p34.tmp.o.cq_o[r_a][lane] = oa;
                sm.w.s234.sub.p34.tmp.o.cq_p[r_a][lane] = pa;
            }
            if (has_b) {
                u32 lim = (r_b + 1u) * cfg.hh;
#pragma unroll 4
                for (u32 c = 0u; c < lim; c++) {
                    float cv = sm.w.s234.cq[r_b][c];
                    float uv = sm.w.s234.sub.p34.u_f32[c][lane];
                    ob = fmaf(cv, uv, ob);
                    pb = fmaf(fabsf(cv), fabsf(uv), pb);
                }
                sm.w.s234.sub.p34.tmp.o.cq_o[r_b][lane] = ob;
                sm.w.s234.sub.p34.tmp.o.cq_p[r_b][lane] = pb;
            }
            __syncthreads();

            bool bad_o = false;
            if (warp < 8u) {
                bad_o = hh_add_cq_check<HH_V32_TILE>(
                    pq_reg, sm.w.s234.sub.p34.tmp.o.cq_o, sm.w.s234.sub.p34.tmp.o.cq_p,
                    warp >> 2u, g, ctx.vc, cnt, v_base, width);
            }
            if (__syncthreads_or(bad_o ? 1 : 0) != 0) use_seq = true;
        }

        u32 u_off = vw << 4u;
        hh_fused_commit_chunk<HH_V32_TILE, HH_V32_NT, false, false>(
            sm.w.seq, ctx, s_reg, desc, sm.row_idx, pq_reg, sm.exp_g,
            hh_smem_addr(&sm.buf_k[ctx.fl & 1u][0][0]),
            hh_smem_addr(&sm.w.s234.sub.p34.u_hilo[0][u_off][0]),
            hh_smem_addr(&sm.w.s234.sub.p34.u_hilo[1][u_off][0]),
            hh_smem_addr(&sm.w.s234.sub.p34.u_hilo[2][u_off][0]),
            q, k, v, decay, rate, out, scale, heads, kv_heads, width, v_base,
            use_seq, prefetch_next, tid, warp, kw, lane, g, t);
    }

    hh_fused_exit<HH_V32_TILE, HH_V32_NT>(
        ctx, s_reg, keep, width, v_base + (vw << 4u), kw, g, t, store);
}

#endif
