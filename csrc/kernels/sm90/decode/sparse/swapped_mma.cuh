#pragma once

#include "config.h"
#include "components/helpers.h"

namespace sm90::decode::sparse {

// A thread owns two KV rows and four heads in a 64x16 accumulator.
CUTE_DEVICE int swapped_head(int local_head, int thread_idx) {
    return (thread_idx % 4) * 2 + local_head % 2 + (local_head / 2) * 8;
}

template<ModelType MODEL_TYPE, int NUM_HEADS>
template<bool DO_QK, typename TMAParams, typename GetRequestInfo>
__device__ __forceinline__ void KernelTemplate<MODEL_TYPE, NUM_HEADS>::swapped_consumer(
    const SparseAttnDecodeParams &params, const TMAParams &tma_params,
    SharedMemoryPlan &plan, const DecodingSchedMeta &sched_meta,
    GetRequestInfo get_request_info
) {
    static_assert(NUM_HEADS == 16 && MODEL_TYPE == ModelType::V4);
    using cutlass::arch::NamedBarrier;
    const int tid = threadIdx.x % 128;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int s_q_idx = blockIdx.y;
    constexpr int VALUE_OFFSET = DO_QK ? 0 : HEAD_DIM_V / 2;

    if constexpr (DO_QK) {
        cutlass::arch::warpgroup_reg_alloc<192>();
    } else {
        cutlass::arch::warpgroup_reg_dealloc<160>();
    }

    auto mma_qk = make_tiled_mma(
        GMMA::MMA_64x16x16_F32BF16BF16_SS<GMMA::Major::K, GMMA::Major::K>{});
    auto mma_pv = make_tiled_mma(
        GMMA::MMA_64x16x16_F32BF16BF16_SS<GMMA::Major::MN, GMMA::Major::K>{});
    auto thr_qk = mma_qk.get_slice(tid);
    auto thr_pv = mma_pv.get_slice(tid);
    auto rO = partition_fragment_C(mma_pv, Shape<_256, _16>{});
    auto cO = thr_pv.partition_C(make_identity_tensor(Shape<_256, _16>{}));
    auto sQ = make_tensor(make_smem_ptr(plan.q.data()), SmemLayoutQ{});
    auto sP = make_tensor(make_smem_ptr(plan.s.data()), SmemLayoutS{});
    // Each eight-lane group supplies the rows of one transposed 8x8 tile.
    bf16* p_store_ptr = &sP(lane % 8 + (lane / 16) * 8, warp * 16 + ((lane / 8) % 2) * 8);
    int k_phase = 0;

    CUTE_NO_UNROLL
    for (int batch_idx = sched_meta.begin_req_idx; batch_idx <= sched_meta.end_req_idx; ++batch_idx) {
        auto args = get_request_info(batch_idx);
        float rM[4], rL[4];
        CUTE_UNROLL
        for (int h = 0; h < 4; ++h) {
            rM[h] = -1e30f;
            rL[h] = 0.0f;
        }
        cute::fill(rO, 0.0f);
        if constexpr (DO_QK) {
            plan.bar_q.wait((sched_meta.begin_req_idx - batch_idx) & 1);
        }

        CUTE_NO_UNROLL
        for (int block_idx = args.start_block_idx; block_idx < args.end_block_idx; ++block_idx) {
            int buf_idx = (block_idx - args.start_block_idx) % NUM_K_BUFS;
            auto sV = make_tensor(
                make_smem_ptr(plan.u.k[buf_idx].data() + SmemLayoutV{}(Int<VALUE_OFFSET>{}, _0{})),
                SmemLayoutHalfV{});

            if constexpr (DO_QK) {
                auto sK = make_tensor(make_smem_ptr(plan.u.k[buf_idx].data()), SmemLayoutK{});
                auto rP = partition_fragment_C(mma_qk, Shape<_64, _16>{});
                plan.bar_k_local_ready[buf_idx].wait((k_phase >> buf_idx) & 1);
                k_phase ^= 1 << buf_idx;
                gemm<true, 0>(mma_qk, thr_qk.partition_fragment_A(sK),
                    thr_qk.partition_fragment_B(sQ), rP);

                if (block_idx != args.start_block_idx) {
                    NamedBarrier(256, NamedBarriers::sScale_and_sS_free).arrive_and_wait_unaligned();
                }

                // Reduce over KV rows: first eight lanes, then four warps.
                CUTE_UNROLL
                for (int h = 0; h < 4; ++h) {
                    float m = -INFINITY;
                    CUTE_UNROLL
                    for (int row = 0; row < 2; ++row) {
                        int i = (h / 2) * 4 + row * 2 + h % 2;
                        int kv_row = warp * 16 + lane / 4 + row * 8;
                        if (!plan.is_kv_valid[buf_idx][kv_row]) rP(i) = -INFINITY;
                        m = max(m, rP(i));
                    }
                    m = max(m, __shfl_xor_sync(0xffffffff, m, 4));
                    m = max(m, __shfl_xor_sync(0xffffffff, m, 8));
                    m = max(m, __shfl_xor_sync(0xffffffff, m, 16));
                    if (lane < 4) plan.max_per_warp[warp][swapped_head(h, tid)] = m;
                }
                NamedBarrier(128, NamedBarriers::warpgroup0_sync).arrive_and_wait_unaligned();

                float old_scale[4];
                CUTE_UNROLL
                for (int h = 0; h < 4; ++h) {
                    int head = swapped_head(h, tid);
                    float m = plan.max_per_warp[0][head];
                    CUTE_UNROLL
                    for (int w = 1; w < 4; ++w) m = max(m, plan.max_per_warp[w][head]);
                    float next_m = max(rM[h], m * params.sm_scale_div_log2);
                    old_scale[h] = exp2f(rM[h] - next_m);
                    rM[h] = next_m;
                    if (tid < 4) plan.sScale[head] = old_scale[h];
                    float sum = 0.0f;
                    CUTE_UNROLL
                    for (int row = 0; row < 2; ++row) {
                        int i = (h / 2) * 4 + row * 2 + h % 2;
                        float p = exp2f(rP(i) * params.sm_scale_div_log2 - next_m);
                        sum += p;
                        rP(i) = p;
                    }
                    // Keep the denominator local until this query segment ends.
                    rL[h] = rL[h] * old_scale[h] + sum;
                }
                __nv_bfloat162 p01 = __float22bfloat162_rn(float2{rP(0), rP(1)});
                __nv_bfloat162 p23 = __float22bfloat162_rn(float2{rP(2), rP(3)});
                __nv_bfloat162 p45 = __float22bfloat162_rn(float2{rP(4), rP(5)});
                __nv_bfloat162 p67 = __float22bfloat162_rn(float2{rP(6), rP(7)});
                SM90_U16x8_STSM_T::copy(
                    *reinterpret_cast<uint32_t*>(&p01),
                    *reinterpret_cast<uint32_t*>(&p23),
                    *reinterpret_cast<uint32_t*>(&p45),
                    *reinterpret_cast<uint32_t*>(&p67),
                    *reinterpret_cast<uint128_t*>(p_store_ptr)
                );
                cutlass::arch::fence_view_async_shared();
                // All P stores must be visible before either warpgroup reads P.
                NamedBarrier(128, NamedBarriers::warpgroup0_sync).arrive_and_wait_unaligned();

                CUTE_UNROLL
                for (int i = 0; i < size(rO); ++i) {
                    rO(i) *= old_scale[(i & 1) + ((i >> 2) & 1) * 2];
                }
                NamedBarrier(256, NamedBarriers::sScale_and_sS_ready).arrive_unaligned();
            } else {
                NamedBarrier(256, NamedBarriers::sScale_and_sS_ready).arrive_and_wait_unaligned();
                float old_scale[4];
                CUTE_UNROLL
                for (int h = 0; h < 4; ++h) old_scale[h] = plan.sScale[swapped_head(h, tid)];
                CUTE_UNROLL
                for (int i = 0; i < size(rO); ++i) {
                    rO(i) *= old_scale[(i & 1) + ((i >> 2) & 1) * 2];
                }
            }

            gemm<false, 0>(mma_pv, thr_pv.partition_fragment_A(sV),
                thr_pv.partition_fragment_B(sP), rO);
            plan.bar_k_avail[buf_idx].arrive();
            if constexpr (!DO_QK) {
                if (block_idx != args.end_block_idx - 1) {
                    NamedBarrier(256, NamedBarriers::sScale_and_sS_free).arrive_unaligned();
                }
            }
        }

        if constexpr (DO_QK) {
            if (tid / 32 == 0 && elect_one_sync()) {
                if (batch_idx != sched_meta.end_req_idx) {
                    auto gQ = flat_divide(
                        tma_params.tma_Q.get_tma_tensor(tma_params.shape_Q)(_, _, s_q_idx, batch_idx + 1),
                        Tile<Int<BLOCK_M>, Int<HEAD_DIM_K>>{})(_, _, _0{}, _0{});
                    launch_tma_copy(tma_params.tma_Q, gQ, sQ, plan.bar_q, TMA::CacheHintSm90::EVICT_FIRST);
                    plan.bar_q.arrive_and_expect_tx(BLOCK_M * HEAD_DIM_K * sizeof(bf16));
                } else {
                    cudaTriggerProgrammaticLaunchCompletion();
                }
            }
            CUTE_UNROLL
            for (int h = 0; h < 4; ++h) {
                float sum = rL[h];
                sum += __shfl_xor_sync(0xffffffff, sum, 4);
                sum += __shfl_xor_sync(0xffffffff, sum, 8);
                sum += __shfl_xor_sync(0xffffffff, sum, 16);
                if (lane < 4) plan.sum_per_warp[warp][swapped_head(h, tid)] = sum;
            }
            NamedBarrier(128, NamedBarriers::warpgroup0_sync).arrive_and_wait_unaligned();

            CUTE_UNROLL
            for (int h = 0; h < 4; ++h) {
                int head = swapped_head(h, tid);
                rL[h] = 0.0f;
                CUTE_UNROLL
                for (int w = 0; w < 4; ++w) rL[h] += plan.sum_per_warp[w][head];
                float denom = rL[h];
                if (args.is_no_split && params.attn_sink) {
                    denom += exp2f(__ldg(params.attn_sink + head) * CUDART_L2E_F - rM[h]);
                }
                if (tid < 4) {
                    plan.sM[head] = rM[h];
                    plan.sL[head] = rL[h];
                    plan.sOScale[head] = rL[h] == 0.0f ? 0.0f : __fdividef(1.0f, denom);
                }
            }
        }

        NamedBarrier(256, NamedBarriers::oBuf_free_and_sL_ready).arrive_and_wait_unaligned();
        auto sO = make_tensor(make_smem_ptr(plan.u.oBuf.data()), SmemLayoutOBuf{});
        auto sAccum = make_tensor(make_smem_ptr(plan.u.oAccumBuf.data()), SmemLayoutOAccumBuf{});
        float output_scale[4];
        CUTE_UNROLL
        for (int h = 0; h < 4; ++h) output_scale[h] = plan.sOScale[swapped_head(h, tid)];
        CUTE_UNROLL
        for (int i = 0; i < size(rO); ++i) {
            int value_dim = VALUE_OFFSET + get<0>(cO(i));
            int head = get<1>(cO(i));
            float value = rO(i) * output_scale[(i & 1) + ((i >> 2) & 1) * 2];
            if (args.is_no_split) sO(head, value_dim) = bf16(value);
            else sAccum(head, value_dim) = value;
        }
        cutlass::arch::fence_view_async_shared();
        NamedBarrier(256, NamedBarriers::epilogue_r2s_ready).arrive_and_wait_unaligned();

        if (args.is_no_split) {
            if (threadIdx.x == 0) {
                SM90_TMA_STORE_5D::copy(&tma_params.tensor_map_o, plan.u.oBuf.data(),
                    0, 0, 0, s_q_idx, batch_idx);
                cute::tma_store_arrive();
            }
            if (threadIdx.x < 16) {
                int head = threadIdx.x;
                params.lse[batch_idx * params.stride_lse_b + s_q_idx * params.stride_lse_s_q + head] =
                    plan.sL[head] == 0.0f ? INFINITY : logf(plan.sL[head]) + plan.sM[head] / float(M_LOG2E);
            }
        } else {
            int local_split = batch_idx == sched_meta.begin_req_idx ? sched_meta.begin_split_idx : 0;
            int split = __ldg(params.num_splits_ptr + batch_idx) + local_split;
            if (elect_one_sync()) {
                CUTE_UNROLL
                for (int head = threadIdx.x / 32; head < 16; head += 8) {
                    float* out = params.o_accum + split * params.stride_o_accum_split +
                        s_q_idx * params.stride_o_accum_s_q + head * params.stride_o_accum_h_q;
                    SM90_BULK_COPY_S2G::copy(&sAccum(head, _0{}), out, HEAD_DIM_V * sizeof(float));
                }
                cute::tma_store_arrive();
            }
            if (threadIdx.x < 16) {
                int head = threadIdx.x;
                params.lse_accum[split * params.stride_lse_accum_split +
                    s_q_idx * params.stride_lse_accum_s_q + head] =
                    plan.sL[head] == 0.0f ? -INFINITY : log2f(plan.sL[head]) + plan.sM[head];
            }
        }
        cute::tma_store_wait<0>();
        sync_all_threads_in_cluster();
    }
}

}
