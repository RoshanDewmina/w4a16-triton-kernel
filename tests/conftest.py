"""Shared setup for the kernel tests.

- With no GPU, run Triton's interpreter (NumPy on CPU). It must be set before triton is imported.
- The engine's minserve/quant.py is the source of truth for the format, so tests import it from there.
"""

import os
import sys
from pathlib import Path

import torch

if not torch.cuda.is_available():
    # On a GPU machine with a broken driver or CPU-only PyTorch, the suite would quietly fall back to
    # the interpreter and skip the GPU-only cases, yet still "pass". REQUIRE_GPU=1 turns that into a failure.
    if os.environ.get("REQUIRE_GPU") == "1":
        raise RuntimeError("REQUIRE_GPU=1 but torch.cuda.is_available() is False: check the driver and the PyTorch build")
    os.environ.setdefault("TRITON_INTERPRET", "1")

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("MINSERVE_PATH", ROOT.parent / "serving-engine"))
sys.path[:0] = [str(ROOT), str(ENGINE)]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def make_case(M, K, N, dtype=torch.float16, bias=False, seed=0, group_size=128):
    """Random inputs as the contract's correctness bar specifies: x ~ N(0,1), W ~ N(0, 0.02)."""
    from minserve.quant import quantize_weight

    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(N, K, generator=g) * 0.02).to(dtype)
    qweight, scales, qzeros = quantize_weight(w, group_size)
    x = torch.randn(M, K, generator=g).to(dtype)
    b = (torch.randn(N, generator=g) * 0.1).to(dtype) if bias else None
    to = lambda t: None if t is None else t.to(DEVICE)
    return to(x), to(qweight), to(scales), to(qzeros), to(b)


def assert_matches_ref(y, x, qweight, scales, qzeros, bias, group_size=128):
    """The contract's bar: max |kernel - ref| <= 1e-2 * max |ref|, with ref in fp32."""
    from minserve.quant import dequantize_weight

    ref = x.float() @ dequantize_weight(qweight, scales, qzeros, group_size)
    if bias is not None:
        ref = ref + bias.float()
    err = (y.float() - ref).abs().max().item()
    bar = 1e-2 * ref.abs().max().item()
    assert y.shape == ref.shape and y.dtype == x.dtype
    assert err <= bar, f"max error {err:.3e} over the bar {bar:.3e}"
