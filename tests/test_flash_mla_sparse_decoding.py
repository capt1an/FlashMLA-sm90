import time
import dataclasses
from typing import Tuple, List, Dict, Optional
import copy

import pytest
import rich.console
import rich.table

import torch
import kernelkit as kk

import flash_mla

import lib
import quant
from lib import TestParam
from lib import RawTestParamForDecode as RawTestParam
import ref

"""
Generate testcase for unit test
"""

def gen_testcase() -> List[RawTestParam]:
    # The DeepSeek-V4.1 KV cache formats (V41 / V41_FP4) are only supported on SM100f
    supports_v41 = torch.cuda.get_device_capability()[0] >= 10
    correctness_cases = []
    corner_cases = []
    for d_qk in [576, 512]:
        for have_extra_k in ([False, True] if d_qk == 512 else [False]):
            for have_extra_topk_len in ([False, True] if have_extra_k else [False]):
                for have_topk_len in ([False, True] if d_qk == 512 else [False]):
                    for h_q in [64, 128]:
                        cur_correctness_cases = [
                            RawTestParam(b, h_q, s_q, 1, s_k, is_varlen, topk,
                                        have_topk_length=have_topk_len,
                                        enable_attn_sink=True,
                                        extra_s_k=extra_s_k,
                                        extra_topk=extra_topk,
                                        block_size=block_size,
                                        extra_block_size=extra_block_size,
                                        have_extra_topk_length=have_extra_topk_len,
                                        d_qk=d_qk,
                                        check_correctness=True,
                                        num_runs=0)
                            for (s_k, topk, block_size) in [
                                (512, 64, 2),
                                (512, 64, 64),
                                (512, 64, 69),
                                (1024, 576, 2),
                                (1024, 576, 61),
                                (2046, 2048, 2),
                                (2046, 2048, 64),
                                (2046, 2048, 576)
                            ]
                            for (extra_s_k, extra_topk, extra_block_size) in ([
                                (512, 64, 2),
                                (512, 64, 64),
                                (512, 64, 69),
                                (1024, 576, 2),
                                (1024, 576, 61),
                                (2046, 2048, 2),
                                (2046, 2048, 64),
                                (2046, 2048, 576)
                            ] if have_extra_k else [(None, None, None)])
                            for b in [4, 74, 321]
                            for s_q in [1, 3]
                            for is_varlen in ([True, False] if (b == 74 and not have_topk_len and not have_extra_topk_len) else [True])
                        ]
                        correctness_cases.extend(cur_correctness_cases)

                        cur_corner_cases = [
                            RawTestParam(b, h_q, s_q, 1, s_k, is_varlen, topk,
                                        is_all_indices_invalid=is_all_indices_invalid,
                                        have_zero_seqlen_k=have_zero_seqlen_k,
                                        have_topk_length=have_topk_len,
                                        enable_attn_sink=enable_attn_sink,
                                        extra_s_k=extra_s_k,
                                        extra_topk=extra_topk,
                                        block_size=block_size,
                                        extra_block_size=extra_block_size,
                                        have_extra_topk_length=have_extra_topk_len,
                                        d_qk=d_qk,
                                        check_correctness=True,
                                        num_runs=0,
                            )
                            for (s_k, topk, block_size) in [
                                (512, 64, 61),
                                (650, 576, 53),
                            ]
                            for (extra_s_k, extra_topk, extra_block_size) in ([
                                (512, 64, 61),
                                (650, 576, 53),
                            ] if have_extra_k else [(None, None, None)])
                            for b in [4, 74, 321]
                            for s_q in [3]
                            for is_varlen in ([True, False] if (b == 74 and not have_topk_len and not have_extra_topk_len) else [True])
                            for is_all_indices_invalid in [True, False]
                            for have_zero_seqlen_k in [True, False]
                            for enable_attn_sink in [True, False]
                            if (is_all_indices_invalid or have_zero_seqlen_k or enable_attn_sink)
                        ]
                        corner_cases.extend(cur_corner_cases)

    # DeepSeek-V4.1: fp8 (V41) KV cache, optionally with an fp4 (V41_FP4) extra KV cache
    if supports_v41:
        for extra_fp4 in [False, True]:
            correctness_cases.extend([
                RawTestParam(b, h_q, s_q, 1, s_k, is_varlen, topk,
                             have_topk_length=have_topk_len,
                             enable_attn_sink=True,
                             extra_s_k=extra_s_k,
                             extra_topk=extra_topk,
                             block_size=block_size,
                             extra_block_size=extra_block_size,
                             have_extra_topk_length=have_extra_topk_len,
                             d_qk=512,
                             kvcache_layout=quant.KVCacheLayout.V41_FP8Sparse,
                             extra_kvcache_layout=quant.KVCacheLayout.V41_FP4 if extra_fp4 else None,
                             check_correctness=True,
                             num_runs=0)
                for h_q in [64, 128]
                for have_extra_topk_len in [False, True]
                for have_topk_len in [False]
                for (s_k, topk, block_size) in [(512, 64, 64), (1024, 576, 61)]
                for (extra_s_k, extra_topk, extra_block_size) in [(512, 64, 64), (650, 576, 53)]
                for b in [4]
                for s_q in [1, 3]
                for is_varlen in [True]
            ])

        # V3.2 geometry with a 352-byte NVFP4-NoPE/fp8-RoPE KV record.
        for h_q in [64, 128]:
            for have_topk_len in [False, True]:
                correctness_cases.extend([
                    RawTestParam(b, h_q, s_q, 1, s_k, is_varlen, topk,
                                 have_topk_length=have_topk_len,
                                 enable_attn_sink=True,
                                 block_size=block_size,
                                 d_qk=576,
                                 kvcache_layout=quant.KVCacheLayout.V32_NVFP4_FP8ROPE,
                                 check_correctness=True,
                                 num_runs=0)
                    for (s_k, topk, block_size) in [
                        (512, 64, 2),
                        (512, 64, 64),
                        (512, 64, 69),
                        (1024, 576, 61),
                        (2046, 2048, 64),
                    ]
                    for b in [4, 74]
                    for s_q in [1, 3]
                    for is_varlen in ([True, False] if (b == 74 and not have_topk_len) else [True])
                ])
            corner_cases.extend([
                RawTestParam(b, h_q, 3, 1, s_k, True, topk,
                             is_all_indices_invalid=is_all_indices_invalid,
                             have_zero_seqlen_k=have_zero_seqlen_k,
                             enable_attn_sink=enable_attn_sink,
                             block_size=block_size,
                             d_qk=576,
                             kvcache_layout=quant.KVCacheLayout.V32_NVFP4_FP8ROPE,
                             check_correctness=True,
                             num_runs=0)
                for (s_k, topk, block_size) in [(512, 64, 61), (650, 576, 53)]
                for b in [4, 74]
                for is_all_indices_invalid in [True, False]
                for have_zero_seqlen_k in [True, False]
                for enable_attn_sink in [True, False]
                if (is_all_indices_invalid or have_zero_seqlen_k or enable_attn_sink)
            ])

    base_and_bszs = [
        # V3.2
        (RawTestParam(0, 128, 2, 1, 32768, True, topk=2048, d_qk=576), [2, 64, 74, 128]),
        # V3.2 geometry with NVFP4 KV cache
        (RawTestParam(0, 128, 2, 1, 32768, True, topk=2048, d_qk=576,
                      kvcache_layout=quant.KVCacheLayout.V32_NVFP4_FP8ROPE), [64, 128]),
        # DeepSeek-V4 CONFIG1
        (RawTestParam(0, 64, 2, 1, 16384, True, topk=128, d_qk=512, extra_s_k=16384, extra_topk=512, block_size=256, extra_block_size=64), [2, 64, 74, 128, 74*2, 256]),
        # DeepSeek-V4 CONFIG2
        (RawTestParam(0, 128, 2, 1, 16384, True, topk=128, d_qk=512, extra_s_k=16384, extra_topk=1024, block_size=256, extra_block_size=64), [2, 64, 74, 128, 74*2, 256]),
        # DeepSeek-V4 CONFIG3
        (RawTestParam(0, 64, 2, 1, 16384, True, topk=128, d_qk=512, extra_s_k=16384, extra_topk=1024, block_size=256, extra_block_size=2, have_extra_topk_length=True), [2, 64, 74, 128, 74*2, 256]),
        # DeepSeek-V4 CONFIG4
        (RawTestParam(0, 128, 2, 1, 16384, True, topk=128, d_qk=512, extra_s_k=16384, extra_topk=1024, block_size=256, extra_block_size=2, have_extra_topk_length=True), [2, 64, 74, 128, 74*2, 256]),
    ]
    if supports_v41:
        base_and_bszs += [
            # DeepSeek-V4.1 CONFIG1 (fp8 V41 KV cache + fp4 V41_FP4 extra KV cache)
            (RawTestParam(0, 64, 2, 1, 16384, True, topk=128, d_qk=512, extra_s_k=16384, extra_topk=512, block_size=256, extra_block_size=64,
                          kvcache_layout=quant.KVCacheLayout.V41_FP8Sparse, extra_kvcache_layout=quant.KVCacheLayout.V41_FP4), [2, 64, 74, 128, 74*2, 256]),
            (RawTestParam(0, 128, 2, 1, 16384, True, topk=128, d_qk=512, extra_s_k=16384, extra_topk=512, block_size=256, extra_block_size=64,
                          kvcache_layout=quant.KVCacheLayout.V41_FP8Sparse, extra_kvcache_layout=quant.KVCacheLayout.V41_FP4), [2, 64, 74, 128, 74*2, 256])
        ]
    performance_cases = [
        # Production cases
        dataclasses.replace(base, b=b)
        for base, bszs in base_and_bszs
        for b in bszs
    ] + [
        # Peak perf cases
        RawTestParam(74*2, h_q, 2, 1, 32768, True, topk=16384, d_qk=d_qk)
        for h_q in [64, 128]
        for d_qk in [512, 576]
    ] + [
        # Peak perf cases, NVFP4 KV cache
        RawTestParam(74*2, h_q, 2, 1, 32768, True, topk=16384, d_qk=576,
                     kvcache_layout=quant.KVCacheLayout.V32_NVFP4_FP8ROPE)
        for h_q in [64, 128]
    ]

    return correctness_cases + corner_cases + performance_cases


@dataclasses.dataclass
class Result:
    is_correct: bool
    compute_memory_ratio: float
    time_usage_per_us: float
    splitkv_time_usage_us: float
    combine_time_usage_us: float
    achieved_tflops: float
    achieved_gBps: float

_counter = kk.Counter()

@torch.inference_mode()
def test_flash_mla(p: TestParam) -> Result:
    if p.seed == -1:
        global _counter
        p.seed = _counter.next()
    assert p.decode

    print("================")
    print(f"Running on {p}")
    torch.cuda.empty_cache()

    t = lib.generate_testcase_for_decode(p)

    tile_scheduler_metadata, _ = flash_mla.get_mla_metadata()
    def run_decode():
        return lib.run_flash_mla_decode(p, t, tile_scheduler_metadata, None)
    
    # We first run the kernel once to generate output data for the correctness test
    # We must do this first, otherwise when allocating tensors for storing answers,
    # it may re-use memory that contains the correct answer, leading to false positives
    if p.check_correctness:
        torch.cuda.synchronize()
        out_ans, lse_ans = run_decode()
        torch.cuda.synchronize()
        # torch.set_printoptions(profile='full')
        # print(tile_scheduler_metadata.tile_scheduler_metadata[:, :7])
    
    # We run the performance test before generating the answer for the correctness test to avoid interference
    performance_result = Result(True, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if p.num_runs == 0:
        performance_result = Result(True, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    else:
        result = kk.bench_kineto(run_decode, p.num_runs)

        splitkv_kernel_name = "flash_fwd_splitkv_mla_fp8_sparse_kernel"
        combine_kernel_name = "flash_fwd_mla_combine_kernel"
        
        # Get individual kernel time usages
        kernel_time_usages_us: Dict[str, Optional[float]] = {}
        def pick_kernel_time_usage(kernel_name: str):
            t = [kernel_name in s for s in result.get_kernel_names()]
            if any(t):
                assert sum(t) == 1
                kernel_time_usages_us[kernel_name] = result.get_kernel_time(kernel_name) * 1e6
            else:
                kernel_time_usages_us[kernel_name] = None
        pick_kernel_time_usage(splitkv_kernel_name)
        pick_kernel_time_usage(combine_kernel_name)

        # Get E2E time usages
        def have_kernel(name: str):
            return kernel_time_usages_us[name] is not None
        
        if kk.is_using_profiling_tools():
            e2e_time_usage_us = 1e6
        else:
            assert have_kernel(splitkv_kernel_name)
            if have_kernel(combine_kernel_name):
                e2e_time_usage_us = result.get_e2e_time(splitkv_kernel_name, combine_kernel_name) * 1e6
            else:
                e2e_time_usage_us = kernel_time_usages_us[splitkv_kernel_name]
        assert e2e_time_usage_us is not None

        flops_and_mem_vol = lib.count_flop_and_mem_vol_for_decode(p, t)

        e2e_time_usage_s = e2e_time_usage_us / 1e6
        theoritical_compute_memory_ratio = flops_and_mem_vol.flop / flops_and_mem_vol.mem_vol
        achieved_tflops = flops_and_mem_vol.flop / e2e_time_usage_s / 1e12
        achieved_gBps = flops_and_mem_vol.mem_vol / e2e_time_usage_s / 1e9
        def print_kernel_time_usage(name: str, short_name: str):
            if kernel_time_usages_us[name] is not None:
                print(f'{short_name} time: {kernel_time_usages_us[name]:.1f} us')
        print(f'Compute/Memory: {theoritical_compute_memory_ratio:.2f}')
        print(f'Time (per): {e2e_time_usage_us:.1f} us')
        print_kernel_time_usage(splitkv_kernel_name, "Splitkv")
        print_kernel_time_usage(combine_kernel_name, "Combine")
        print(f'TFlops: {achieved_tflops:.1f}')
        print(f'GB/s: {achieved_gBps:.0f}')

        performance_result = Result(True, theoritical_compute_memory_ratio, e2e_time_usage_us, kernel_time_usages_us[splitkv_kernel_name] or 0.0, kernel_time_usages_us[combine_kernel_name] or 0.0, achieved_tflops, achieved_gBps)
    
    is_correct = True
    if p.check_correctness:
        torch.cuda.synchronize()
        with torch.profiler.record_function("reference_flash_mla"):
            out_ref, lse_ref = ref.ref_sparse_attn_decode(p, t)

        is_out_correct = kk.check_is_allclose("out", out_ans, out_ref, abs_tol=1e-3, rel_tol=2.01/128, cos_diff_tol=5e-6)
        is_lse_correct = kk.check_is_allclose("lse", lse_ans, lse_ref, abs_tol=1e-6, rel_tol=8.01/65536)
        is_correct &= is_out_correct and is_lse_correct

    performance_result.is_correct = is_correct
    return performance_result


@pytest.mark.parametrize("sink", [False, True])
@pytest.mark.parametrize("mode", ["fixed", "lengths", "empty"])
@pytest.mark.parametrize(
    "batch,topk,extra_topk,seq_q,page_size",
    [
        (1, 64, None, 1, 64),
        (1, 2048, None, 1, 64),
        (32, 128, None, 1, 64),
        (32, 128, 512, 1, 64),
        (79, 128, 512, 1, 64),
        (256, 128, 512, 1, 64),
        (4, 576, 640, 3, 69),
        (4, 64, None, 3, 69),
    ],
)
def test_h16_swapped_sparse_decode(
    batch, topk, extra_topk, seq_q, page_size, mode, sink
):
    """H16 matches the reference across split, persistent and empty KV tasks."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("H16 swapped decode requires SM90")
    raw = RawTestParam(
        batch, 16, seq_q, 1, max(topk, 256), mode == "lengths", topk,
        d_qk=512,
        block_size=page_size,
        extra_topk=extra_topk,
        extra_s_k=extra_topk,
        extra_block_size=64 if extra_topk else None,
        have_topk_length=mode == "lengths",
        have_extra_topk_length=mode == "lengths" and extra_topk is not None,
        have_zero_seqlen_k=mode == "lengths",
        is_all_indices_invalid=mode == "empty",
        enable_attn_sink=sink,
        num_runs=0,
        seed=17,
    )
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"):
            assert test_flash_mla(raw.to_test_param()).is_correct
    finally:
        torch.set_default_dtype(previous_dtype)


def test_h16_denominator_with_increasing_logits():
    """Local sums must rescale when later KV tiles raise the softmax maximum."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("H16 swapped decode requires SM90")
    p = RawTestParam(
        79, 16, 1, 1, 1024, False, 1024, d_qk=512, block_size=64,
        enable_attn_sink=False, num_runs=0, seed=43,
    ).to_test_param()
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"), torch.inference_mode():
            case = lib.generate_testcase_for_decode(p)
            case.q.zero_()
            case.q[..., 0] = 1
            case.sm_scale = 1.0
            scope = case.kv_scope
            indices = scope.indices_in_kvcache.reshape(-1).long()
            logits = torch.arange(1024, dtype=torch.float32) / 128 - 4
            scope.blocked_k.view(-1, 512)[indices, 0] = logits.repeat(79).bfloat16()
            scope.quant_and_dequant_()
            metadata, _ = flash_mla.get_mla_metadata()
            actual, lse = lib.run_flash_mla_decode(p, case, metadata, None)
            expected, expected_lse = ref.ref_sparse_attn_decode(p, case)
            assert kk.check_is_allclose(
                "out", actual, expected, abs_tol=1e-3,
                rel_tol=2.01 / 128, cos_diff_tol=5e-6,
            )
            assert kk.check_is_allclose(
                "lse", lse, expected_lse, abs_tol=1e-6, rel_tol=8.01 / 65536,
            )
    finally:
        torch.set_default_dtype(previous_dtype)


@pytest.mark.parametrize("batch", [1, 79])
def test_h16_padded_storage_with_graph(batch):
    """Decode a H16 view of H64 storage without overwriting the other heads."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("H16 swapped decode requires SM90")
    p = RawTestParam(
        batch, 16, 1, 1, 256, False, 128, d_qk=512,
        extra_s_k=1024, extra_topk=512, extra_block_size=64,
        have_topk_length=True, have_extra_topk_length=True, seed=29,
        num_runs=0,
    ).to_test_param()
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"), torch.inference_mode():
            case = lib.generate_testcase_for_decode(p)
            q_storage = torch.zeros((batch, 1, 64, 512))
            q_storage[:, :, :16].copy_(case.q)
            case.q = q_storage[:, :, :16]
            out_storage = torch.full_like(q_storage, 23)
            out = out_storage[:, :, :16]
            metadata, _ = flash_mla.get_mla_metadata()
            expected, expected_lse = lib.run_flash_mla_decode(p, case, metadata, None)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result, lse = lib.run_flash_mla_decode(p, case, metadata, None, out)
            for _ in range(3):
                out.zero_()
                graph.replay()
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            torch.testing.assert_close(lse, expected_lse, rtol=0, atol=0)
            assert torch.all(out_storage[:, :, 16:] == 23)
    finally:
        torch.set_default_dtype(previous_dtype)


@pytest.mark.parametrize("heads,dim,batch", [
    (64, 512, 4), (64, 512, 79), (128, 512, 4), (128, 512, 79),
    (64, 576, 4), (128, 576, 79),
])
def test_original_sparse_decode_regression(heads, dim, batch):
    """Keep the existing SM90 head layouts correct alongside H16."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("SM90 regression")
    p = RawTestParam(
        batch, heads, 1, 1, 1024, True, 576, d_qk=dim,
        have_topk_length=dim == 512, num_runs=0, seed=37,
    ).to_test_param()
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"):
            assert test_flash_mla(p).is_correct
    finally:
        torch.set_default_dtype(previous_dtype)


def main():
    dtype = torch.bfloat16
    device = torch.device("cuda:0")
    torch.set_default_dtype(dtype)
    torch.set_default_device(device)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('high')
    torch.set_num_threads(32)

    raw_testcases = gen_testcase()
    testcases = [t.to_test_param() for t in raw_testcases]

    print(f"{kk.colors['CYAN_BG']}{len(testcases)} testcases to run{kk.colors['CLEAR']}")

    is_no_cooldown = lib.is_no_cooldown()
    num_testcases_len = len(str(len(testcases)))
    failed_cases = []
    results: List[Tuple[TestParam, Result]] = []
    for testcase_idx, testcase in enumerate(testcases):
        if testcase != testcases[0] and testcase.num_runs > 0 and not is_no_cooldown:
            time.sleep(0.3) # Cooldown
        print(f"[{testcase_idx+1:{num_testcases_len}d}/{len(testcases)}, {testcase_idx/len(testcases)*100:3.0f}%]  ", end='')
        result = test_flash_mla(testcase)
        results.append((testcase, result))
        if not result.is_correct:
            failed_cases.append(testcase)
            import sys
            sys.exit(1)

    console = rich.console.Console(width=120)
    table = rich.table.Table(show_header=True, header_style="bold cyan")
    table.add_column("topk")
    table.add_column("Bsz")
    table.add_column("h_q&k")
    table.add_column("sq")
    table.add_column("sk")
    table.add_column("d_qk")
    table.add_column("Feats")
    table.add_column("C/M")
    table.add_column("TFlops")
    table.add_column("GBps")
    table.add_column("us")
    table.add_column(" ")

    for testcase, result in results:
        assert testcase.decode
        topk_str = f"{testcase.topk}" if testcase.decode.extra_topk is None else f"{testcase.topk}+{testcase.decode.extra_topk}"
        table.add_row(
            topk_str,
            str(testcase.decode.b),
            f"{testcase.h_q:3d} {testcase.h_kv}",
            str(testcase.s_q),
            str(testcase.s_kv),
            str(testcase.d_qk),
            " V"[testcase.decode.is_varlen] + " L"[testcase.have_topk_length] + " E"[testcase.decode.have_extra_topk_length],
            f"{result.compute_memory_ratio:3.0f}",
            f"{result.achieved_tflops:3.0f}",
            f"{result.achieved_gBps:4.0f}",
            f"{result.time_usage_per_us:4.1f}",
            "" if result.is_correct else "X"
        )
    console.print(table)

    def geomean(l) -> float:
        import numpy
        return numpy.exp(numpy.mean(numpy.log(l)))
    
    num_correct_testcases = [result.is_correct for t, result in results if t.check_correctness].count(True)
    num_correctness_cases = sum([1 for t in testcases if t.check_correctness])
    if num_correct_testcases == num_correctness_cases:
        print(f"{kk.colors['GREEN_BG']}{num_correct_testcases}/{num_correctness_cases} correctness cases passed{kk.colors['CLEAR']}")
    else:
        print(f"{kk.colors['RED_BG']}{num_correct_testcases}/{num_correctness_cases} correctness cases passed{kk.colors['CLEAR']}")
        for t in failed_cases:
            print(f"\t{t},")

    valid_achieved_tflops = [result.achieved_tflops for _, result in results if result.achieved_tflops > 0.1]
    if len(valid_achieved_tflops) > 0:
        achieved_tflops_geomean = geomean(valid_achieved_tflops)    # > 0.1 to prune out correctness cases
        print(f"TFlops     geomean: {achieved_tflops_geomean:.1f}")
    

if __name__ == "__main__":
    main()
