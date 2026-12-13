"""Milestone 3: time the kernel against fp16 and naive baselines, per shape and per M.

    python bench/bench.py                  # all contract shapes, writes results/<gpu>.csv
    python bench/bench.py --quick          # 2 shapes, to check everything works before a long run

Timing uses triton.testing.do_bench: it warms up first (the first call includes JIT compilation,
which is not the kernel's speed), flushes L2 between runs so weights really come from memory, and
times with CUDA events, because GPU launches are asynchronous and a Python timer would only
measure how long it took to queue the work.

Two limits to state next to any number from this script:
- Tiles are fixed and untuned (BM16 BN64 BK64), so at large M part of the slowdown is poor tiling,
  not only the GPU becoming compute-bound. Autotuning (M4c) is needed before claiming the crossover.
- It measures GPU time only. Python and launch overhead (several microseconds) is hidden, and at
  M = 1 the kernel itself takes about that long, so end-to-end decode numbers belong to M5.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
from triton.testing import do_bench

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), os.environ.get("MINSERVE_PATH", str(ROOT.parent / "serving-engine"))]
from minserve.quant import quantize_weight  # noqa: E402
from triton_kernel import quant_linear      # noqa: E402
from triton_kernel.configs import quant_linear_auto  # noqa: E402  (uses W4A16_TUNED if set)

SHAPES = [(1536, 1536), (1536, 256), (1536, 8960), (8960, 1536), (2048, 8192)]  # (K, N)
MS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 2048]
G = 128


def naive_dequant_then_matmul(x, qweight, scales, qzeros):
    """What you would write without a fused kernel: build the fp16 weight in HBM, then cuBLAS."""
    shifts = torch.arange(0, 32, 4, device=x.device, dtype=torch.int32)
    q = ((qweight[:, None, :] >> shifts[None, :, None]) & 0xF).reshape(-1, qweight.shape[1])
    g = torch.arange(q.shape[0], device=x.device) // G
    w = (q - qzeros[g].int()).to(x.dtype) * scales[g]
    return x @ w


def tinygemm_fn(x, K, N):
    """PyTorch's built-in int4 kernel (tinygemm), as an existing baseline. bf16 only, with its own
    packing, so it gets random weights in its own format: this is a speed comparison, not a
    correctness one. Returns None if this PyTorch or GPU does not support it."""
    try:
        xb = x.to(torch.bfloat16)
        w_u8 = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=x.device)
        packed = torch.ops.aten._convert_weight_to_int4pack(w_u8, 8)
        sz = torch.randn(K // G, N, 2, device=x.device, dtype=torch.bfloat16) * 0.01
        fn = lambda: torch.ops.aten._weight_int4pack_mm(xb, packed, G, sz)
        fn()
        return fn
    except Exception as e:  # noqa: BLE001
        print(f"  tinygemm unavailable: {type(e).__name__}: {str(e).splitlines()[0][:120]}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "benchmarks need a GPU"

    shapes, ms = (SHAPES[:2], [1, 16, 256]) if args.quick else (SHAPES, MS)
    gpu = torch.cuda.get_device_name()
    props = torch.cuda.get_device_properties(0)
    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                            capture_output=True, text=True).stdout.strip()
    env = dict(gpu=gpu, torch=torch.__version__, triton=triton.__version__, cuda=torch.version.cuda,
               driver=driver, capability=f"sm_{props.major}{props.minor}", sms=props.multi_processor_count,
               memory_gb=round(props.total_memory / 1e9, 1),
               note="untuned tiles (BM16 BN64 BK64); GPU time only, launch overhead not included",
               tuned_table=os.environ.get("W4A16_TUNED") or None)
    out = Path(args.out or ROOT / "results" / f"{gpu.replace(' ', '_')}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".env.json").write_text(json.dumps(env, indent=2))
    print(json.dumps(env))

    rows = []
    for K, N in shapes:
        torch.manual_seed(0)
        w = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02
        qw, s, z = quantize_weight(w, G)
        for M in ms:
            x = torch.randn(M, K, device="cuda", dtype=torch.float16)
            fns = {
                "fp16_cublas": lambda: F.linear(x, w),
                "naive_dequant": lambda: naive_dequant_then_matmul(x, qw, s, z),
                "triton_w4": lambda: quant_linear(x, qw, s, z, G),
                "triton_w4_unpack_once": lambda: quant_linear(x, qw, s, z, G, unpack_once=True),
                # split-K only matters when the plain grid is too small to fill the GPU (small M)
                "triton_w4_split4": (lambda: quant_linear(x, qw, s, z, G, split_k=4)) if M <= 64 else None,
                "triton_w4_split8": (lambda: quant_linear(x, qw, s, z, G, split_k=8)) if M <= 64 else None,
                # Tiles picked per (shape, M): from the sweep's tuned table if W4A16_TUNED names one, else defaults.
                "triton_w4_auto": lambda: quant_linear_auto(x, qw, s, z, G),                       # contract-safe
                "triton_w4_auto_split": lambda: quant_linear_auto(x, qw, s, z, G, allow_split_k=True),
                "tinygemm_w4": tinygemm_fn(x, K, N),
            }
            # Bytes that must cross HBM at minimum: weights + activations in + outputs out.
            act = 2 * M * K + 2 * M * N
            bytes_ = {"fp16_cublas": 2 * K * N + act,
                      "triton_w4": K * N // 2 + 3 * (K // G) * N + act}   # 2 B scale + 1 B zero
            for v in ("unpack_once", "split4", "split8", "auto", "auto_split"):
                bytes_[f"triton_w4_{v}"] = bytes_["triton_w4"]
            bytes_["tinygemm_w4"] = K * N // 2 + 4 * (K // G) * N + act
            for name, fn in fns.items():
                if fn is None:
                    continue
                if name.startswith("triton_w4_"):   # every variant must be correct before it is timed
                    base = fns["triton_w4"]().float()
                    assert (fn().float() - base).abs().max() <= 1e-2 * base.abs().max(), name
                ms_ = do_bench(fn, warmup=25, rep=100, return_mode="median")
                b = bytes_.get(name)
                row = dict(K=K, N=N, M=M, impl=name, us=round(ms_ * 1e3, 2),
                           gbps=round(b / (ms_ * 1e-3) / 1e9, 1) if b else "",
                           tflops=round(2 * M * N * K / (ms_ * 1e-3) / 1e12, 2))
                rows.append(row)
                print(row, flush=True)

    with out.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
