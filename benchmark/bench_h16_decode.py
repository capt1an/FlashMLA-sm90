"""Compare native H16 with H64 padding in separate FlashMLA processes.

Put the selected compiled package and FlashMLA/tests on PYTHONPATH. Planning,
padding, input generation and reference checks are outside the timed graph.
"""

import argparse
import dataclasses
import hashlib
import importlib.metadata
import itertools
import json
import os
import statistics
from pathlib import Path


def tensor_digest(tensor):
    import torch

    data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def run_case(batch, kv_length, heads, dry_runs, repeats):
    import flash_mla
    import kernelkit as kk
    import lib
    import ref
    import torch
    from flashinfer.testing import bench_gpu_time_with_cupti

    param = lib.RawTestParamForDecode(
        b=batch,
        h_q=64,
        s_q=1,
        h_kv=1,
        s_kv=4096,
        is_varlen=False,
        topk=128,
        block_size=256,
        extra_s_k=1024 if kv_length > 128 else None,
        extra_topk=kv_length - 128 if kv_length > 128 else None,
        extra_block_size=64 if kv_length > 128 else None,
        d_qk=512,
        num_runs=0,
        seed=19000 + batch + kv_length,
    ).to_test_param()
    case = lib.generate_testcase_for_decode(param)
    q_storage = case.q.contiguous()
    q_storage[:, :, 16:].zero_()
    sink_storage = case.attn_sink.contiguous()
    sink_storage[16:].zero_()
    param = dataclasses.replace(param, h_q=heads)
    case = dataclasses.replace(
        case,
        p=param,
        q=q_storage[:, :, :heads],
        attn_sink=sink_storage[:heads],
        sm_scale=512**-0.5,
    )
    for scope in (case.kv_scope, case.extra_kv_scope):
        if scope is not None:
            scope.indices_in_kvcache = scope.indices_in_kvcache.contiguous()

    fingerprints = {
        "q16": tensor_digest(q_storage[:, :, :16]),
        "sink16": tensor_digest(sink_storage[:16]),
    }
    for name, scope in (("swa", case.kv_scope), ("extra", case.extra_kv_scope)):
        if scope is not None:
            indices = scope.indices_in_kvcache
            assert bool((indices >= 0).all())
            fingerprints[f"{name}_indices"] = tensor_digest(indices)
            selected = scope.blocked_k.reshape(-1, 512).index_select(
                0, indices.flatten().long()
            )
            fingerprints[f"{name}_selected_kv"] = tensor_digest(selected)
            del selected

    metadata, placeholder = flash_mla.get_mla_metadata()
    out_storage = torch.full_like(q_storage, 23)
    out = out_storage[:, :, :heads]

    def invoke():
        return lib.run_flash_mla_decode(param, case, metadata, placeholder, out)

    actual, lse = invoke()
    reference_param = dataclasses.replace(param, h_q=16)
    reference_case = dataclasses.replace(
        case,
        p=reference_param,
        q=q_storage[:, :, :16],
        attn_sink=sink_storage[:16],
    )
    expected, expected_lse = ref.ref_sparse_attn_decode(reference_param, reference_case)

    def check_output(actual_out, actual_lse):
        assert kk.check_is_allclose(
            "out16",
            actual_out[:, :, :16],
            expected,
            abs_tol=1e-3,
            rel_tol=2.01 / 128,
            cos_diff_tol=5e-6,
        ), "Output reference check failed"
        assert kk.check_is_allclose(
            "lse16",
            actual_lse[:, :16],
            expected_lse,
            abs_tol=1e-6,
            rel_tol=8.01 / 65536,
        ), "LSE reference check failed"
        if heads == 16:
            assert bool((out_storage[:, :, 16:] == 23).all())

    check_output(actual, lse)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out, graph_lse = invoke()
    graph.replay()
    torch.cuda.synchronize()
    check_output(graph_out, graph_lse)
    del graph, graph_out, graph_lse

    rows = metadata.tile_scheduler_metadata.cpu().tolist()
    schedule = {
        "num_ctas": len(rows),
        # The eighth int is padding; idle CTA fields are not meaningful.
        "active_ctas": [
            [i, *row[:7]]
            for i, row in enumerate(rows)
            if 0 <= row[0] < batch and row[0] <= row[1]
        ],
        "num_splits": metadata.num_splits.cpu().tolist(),
    }
    times_ms = bench_gpu_time_with_cupti(
        invoke,
        dry_run_iters=dry_runs,
        repeat_iters=repeats,
        use_cuda_graph=True,
        cold_l2_cache=True,
    )
    torch.cuda.synchronize()
    check_output(*invoke())
    times_us = [float(t) * 1000 for t in times_ms]
    assert len(times_us) == repeats and all(t > 0 for t in times_us)
    median_us = statistics.median(times_us)
    ordered = sorted(times_us)
    useful_flops = 4 * batch * 16 * kv_length * 512
    ideal_bytes = batch * (kv_length * 584 + 2 * 16 * 512 * 2)
    return {
        "batch": batch,
        "kv_length": kv_length,
        "heads": heads,
        "median_us": median_us,
        "p10_us": ordered[int(0.1 * (len(ordered) - 1))],
        "p90_us": ordered[int(0.9 * (len(ordered) - 1))],
        "useful_tflops": useful_flops / (median_us * 1e6),
        "ideal_kv_q_o_gbps": ideal_bytes / (median_us * 1000),
        "samples_us": times_us,
        "correctness": "passed_eager_and_graph",
        "max_abs_out_error": float(
            (actual[:, :, :16].float() - expected.float()).abs().max()
        ),
        "inputs": fingerprints,
        "schedule": schedule,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("baseline", "candidate"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", nargs="+", type=int, default=[32, 64, 256])
    parser.add_argument("--kv-lengths", nargs="+", type=int, default=[128, 256, 640])
    parser.add_argument("--dry-runs", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=300)
    args = parser.parse_args()
    if any(b <= 0 for b in args.batches):
        parser.error("batches must be positive")
    if any(n < 128 or n > 1152 or n % 64 for n in args.kv_lengths):
        parser.error("KV lengths must be multiples of 64 in [128, 1152]")
    if args.dry_runs < 1 or args.repeats < 10:
        parser.error("need positive warmups and at least ten samples")

    import flash_mla
    import torch
    from cupti import cupti  # noqa: F401

    assert int(importlib.metadata.version("cupti-python").split(".")[0]) >= 13
    assert torch.cuda.device_count() == 1, "Expose exactly one GPU"
    assert torch.cuda.get_device_capability() == (9, 0), "This experiment needs SM90"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_default_dtype(torch.bfloat16)
    torch.set_num_threads(4)
    package = Path(flash_mla.__file__).parent
    binary = next(package.glob("_flashmla_C*.so"))
    result = {
        "variant": args.variant,
        "binary": str(binary),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "sm_count": torch.cuda.get_device_properties(0).multi_processor_count,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cupti": importlib.metadata.version("cupti-python"),
        "timing": "CUPTI GPU span, CUDA graph, cold L2, main+combine",
        "excluded": "planning, Q padding, allocations, correctness checks",
        "config": vars(args) | {"output": str(args.output)},
        "cases": [],
    }
    with torch.device("cuda"), torch.inference_mode():
        for batch, kv_length in itertools.product(args.batches, args.kv_lengths):
            row = run_case(
                batch,
                kv_length,
                64 if args.variant == "baseline" else 16,
                args.dry_runs,
                args.repeats,
            )
            result["cases"].append(row)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(
                f"{args.variant} B={batch} KV={kv_length}: "
                f"{row['median_us']:.3f} us, correctness passed",
                flush=True,
            )


if __name__ == "__main__":
    main()
