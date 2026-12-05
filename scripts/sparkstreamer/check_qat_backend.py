# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import argparse
import sys


def main() -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "check the MXFP8 QAT packed backend").splitlines()[0])
    p.add_argument("--rows", type=int, default=512)
    p.add_argument("--k", type=int, default=5376)
    p.add_argument("--n", type=int, default=7168)
    p.add_argument("--verify", action="store_true", help="run and time one GEMM")
    args = p.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("no CUDA device", file=sys.stderr)
        return 2

    import os

    from sparkstreamer.serving import quantization as qk
    from sparkstreamer.serving.quantization import _select_backend

    major, minor = torch.cuda.get_device_capability()
    device = torch.device("cuda", 0)
    print(f"device   : {torch.cuda.get_device_name(0)} (sm_{major}{minor})")
    print(f"requested: SPARKSTREAMER_QAT_GEMM={os.environ.get('SPARKSTREAMER_QAT_GEMM', 'auto')!r}")
    print(f"native   : {qk.native_supported(device)}  (block-scaled MMA, SM100/SM120)")
    print(f"fp8      : {qk.fp8_hopper_supported(device)}  (e4m3 tensor core, SM89+)")
    try:
        backend = _select_backend(device)
    except ValueError as exc:
        print(f"selected : REFUSED -- {exc}", file=sys.stderr)
        return 1
    print(f"selected : {backend}")

    if backend == "fake":
        print("\nThis card will dequantize and use BF16 matmul. Correct, but slower "
              "than plain BF16 -- quantization buys nothing here.", file=sys.stderr)

    if not args.verify:
        return 0 if backend in ("native", "fp8") else 1

    if backend == "fake":
        print("\nnothing to verify: no packed kernel on this card", file=sys.stderr)
        return 1

    torch.manual_seed(42)
    x = torch.randn(args.rows, args.k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(args.n, args.k, device="cuda", dtype=torch.bfloat16)
    ref = torch.nn.functional.linear(x, w)

    wc, ws = qk.quantize_mxfp8(w)
    xc, xs = qk.quantize_mxfp8(x)

    if backend == "fp8":
        w_cache = qk.prepare_fp8_weight(wc, ws)
        run = lambda: qk.fp8_linear_cached(x, w_cache, out_dtype=torch.bfloat16)
    else:
        run = lambda: qk.mxfp8_gemm(xc, xs, wc, ws, out_dtype=torch.bfloat16, native=True)

    out = run()
    torch.cuda.synchronize()
    if backend == "fp8":
        print(f"fp8_mm_mode={qk._FP8_MM_MODE}")
    rel = ((out.float() - ref.float()).pow(2).mean().sqrt()
           / ref.float().pow(2).mean().sqrt()).item()
    print(f"\nquantized GEMM vs BF16 relative RMS: {100 * rel:.3f}%")

    def bench(fn, warmup=10, iters=30):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        times.sort()
        return times[len(times) // 2]

    ms_bf16 = bench(lambda: torch.nn.functional.linear(x, w))
    ms_quant = bench(run)
    print(f"BF16  {ms_bf16:7.3f} ms")
    print(f"quant {ms_quant:7.3f} ms   ({ms_bf16 / ms_quant:.3f}x)")

    if backend == "fp8" and rel > 0.06:
        print(f"\nFAIL: quantized GEMM relative RMS {100 * rel:.1f}% exceeds the 6% threshold for the "
              "fp8 path; the earlier per-tensor bridge measured ~5.5% on an H200.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
