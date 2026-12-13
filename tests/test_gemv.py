"""Milestone 4d: the GEMV (no tl.dot) decode path matches both references and kernel.quant_linear.

Same checks as test_kernel.py and test_crosscheck.py, aimed at what is new here: BLOCK_M below 16
(including tiles that stick out past M), fp32 dequantization, and split-K reused from kernel.py.
bf16 needs a GPU (the interpreter has no bf16), so those cases skip on CPU.
"""

import numpy as np
import pytest
import torch

from conftest import DEVICE, assert_matches_ref, make_case
from independent_reference import quant_linear_spec
from triton_kernel import quant_linear, quant_linear_gemv
from triton_kernel.gemv import _launch

ON_GPU = DEVICE == "cuda"

# Contract (K, N) pairs; the decode Ms this path is meant for.
SHAPES = [(128, 128), (1536, 256), (1536, 1536), (1536, 8960), (8960, 1536), (2048, 8192)]
MS = [1, 2, 3, 5, 8, 16]

# (program, k-step) pairs above which a case is too slow for the interpreter (~5 ms per step).
CPU_BUDGET = 1200


def pick_block_m(M):
    """Largest power of two <= min(M, 8): the natural choice per M, and it leaves ragged M tiles."""
    bm = 1
    while bm * 2 <= min(M, 8):
        bm *= 2
    return bm


def interpreter_steps(M, K, N, bm, bn=64, bk=64):
    return -(-M // bm) * -(-N // bn) * (K // bk)


def check_both_refs(y, x, qw, s, z, b):
    assert_matches_ref(y, x, qw, s, z, b)                       # reference 1: minserve
    spec = quant_linear_spec(x, qw, s, z, 128, b)               # reference 2: float64, from the spec
    err = np.abs(y.cpu().double().numpy() - spec).max()
    assert err <= 1e-2 * np.abs(spec).max(), f"{err:.3e} off the spec reference"


@pytest.mark.parametrize("K,N", SHAPES)
@pytest.mark.parametrize("M", MS)
def test_contract_shapes_fp16(M, K, N):
    bm = pick_block_m(M)
    if not ON_GPU and interpreter_steps(M, K, N, bm) > CPU_BUDGET:
        pytest.skip("too slow for the CPU interpreter; runs on GPU")
    x, qw, s, z, b = make_case(M, K, N, bias=(M % 2 == 1), seed=M + K)
    check_both_refs(quant_linear_gemv(x, qw, s, z, 128, b, block_m=bm), x, qw, s, z, b)


@pytest.mark.skipif(not ON_GPU, reason="the interpreter has no bf16 support; runs on GPU")
@pytest.mark.parametrize("split_k", [1, 4])
@pytest.mark.parametrize("K,N", SHAPES)
@pytest.mark.parametrize("M", [1, 5, 16])
def test_contract_shapes_bf16(M, K, N, split_k):
    x, qw, s, z, b = make_case(M, K, N, dtype=torch.bfloat16, bias=True)
    y = quant_linear_gemv(x, qw, s, z, 128, b, block_m=pick_block_m(M), split_k=split_k)
    assert_matches_ref(y, x, qw, s, z, b)


@pytest.mark.parametrize("split_k", [1, 2, 3])
@pytest.mark.parametrize("block_m", [1, 2, 4, 8])
@pytest.mark.parametrize("M", MS)
def test_block_m_and_split_k_grid(M, block_m, split_k):
    # N = 136 is ragged for BLOCK_N = 64 (last column tile mostly outside), and every M that is not a
    # multiple of block_m leaves a row tile sticking out past M. Split 3 uses K = 512 (8 k-tiles of 64),
    # so its slices are uneven (3, 3, 2).
    K = 512 if split_k == 3 else 384
    x, qw, s, z, b = make_case(M, K, 136, bias=(block_m % 2 == 0), seed=M * 13 + block_m)
    y = quant_linear_gemv(x, qw, s, z, 128, b, block_m=block_m, split_k=split_k)
    check_both_refs(y, x, qw, s, z, b)


@pytest.mark.parametrize("bn,bk", [(8, 16), (16, 8), (32, 128), (128, 16), (64, 64)])
def test_block_sizes_do_not_change_the_answer(bn, bk):
    x, qw, s, z, b = make_case(6, 128, 200, bias=True, seed=bn + bk)
    check_both_refs(quant_linear_gemv(x, qw, s, z, 128, b, block_m=4, block_n=bn, block_k=bk), x, qw, s, z, b)


@pytest.mark.parametrize("M,block_m", [(1, 2), (3, 4), (5, 8), (9, 8)])
def test_edge_tiles_write_nothing_outside_y(M, block_m):
    # The output is a window into a bigger buffer full of a sentinel value. Row tiles that stick out
    # past M and the column tile that sticks out past N must leave everything outside the window
    # alone. Without this, a missing store mask on a GPU silently overwrites a neighbouring tensor.
    x, qw, s, z, b = make_case(M, 256, 72, bias=True)
    big = torch.full((M + 8, 72 + 64), 777.0, dtype=x.dtype, device=x.device)
    out = big[:M, :72]
    _launch(x, qw, s, z, b, out, 128, block_m, 64, 64, 4, 2, 1)
    assert (big[M:] == 777.0).all() and (big[:, 72:] == 777.0).all()
    check_both_refs(out, x, qw, s, z, b)


def test_large_m_still_correct():
    # Meant for M <= 16, but the contract says any M >= 1, so a bigger M must still be right.
    x, qw, s, z, b = make_case(37, 256, 72, bias=True)
    check_both_refs(quant_linear_gemv(x, qw, s, z, 128, b, block_m=8), x, qw, s, z, b)


@pytest.mark.parametrize("split_k", [1, 2])
def test_strided_x_view(split_k):
    big, qw, s, z, b = make_case(10, 256, 40, bias=True)
    x = big[::2]                                     # every other row: row stride 2K
    assert not x.is_contiguous()
    check_both_refs(quant_linear_gemv(x, qw, s, z, 128, b, block_m=2, split_k=split_k), x, qw, s, z, b)


def test_high_nibble_sign_trap():
    # Every weight quantizes to 15, so nibble 7 is 0xF and every int32 is negative. Without & 0xF
    # after the shift, those weights would come back as -1, not 15. (Same idea as test_kernel.py.)
    from minserve.quant import quantize_weight

    K, N = 128, 64
    w = torch.full((N, K), 0.02, dtype=torch.float16)
    w[:, 0] = -0.01
    qw, s, z = quantize_weight(w, 128)
    assert (qw < 0).all(), "test setup: every packed word should have its sign bit set"
    x = torch.randn(2, K, dtype=torch.float16)
    to = lambda t: t.to(DEVICE)
    for bm in (1, 2):
        y = quant_linear_gemv(to(x), to(qw), to(s), to(z), 128, block_m=bm)
        check_both_refs(y, to(x), to(qw), to(s), to(z), None)


def test_extreme_codes_and_zero_points():
    # Hand-built words: nibbles 0 and 15 everywhere, a different value in every nibble (so a wrong
    # shift order shows), zero points 0 or 15, and scales over four orders of magnitude per group
    # (so a wrong group index shows).
    K, N, M = 512, 72, 3
    g = torch.Generator().manual_seed(0)
    codes = torch.tensor([0x00000000, 0xFFFFFFFF, 0x0F0F0F0F, 0xF0F0F0F0, 0x76543210, 0x89ABCDEF],
                         dtype=torch.int64)
    pick = torch.randint(0, len(codes), (K // 8, N), generator=g)
    qw = ((codes[pick] + 2**31) % 2**32 - 2**31).to(torch.int32)
    z = torch.randint(0, 2, (K // 128, N), generator=g).to(torch.uint8) * 15
    s = (10.0 ** torch.randint(-3, 1, (K // 128, N), generator=g).float()).half()
    x = torch.randn(M, K, generator=g).half()
    to = lambda t: t.to(DEVICE)
    for split_k in (1, 3):
        y = quant_linear_gemv(to(x), to(qw), to(s), to(z), 128, block_m=2, split_k=split_k)
        check_both_refs(y, to(x), to(qw), to(s), to(z), None)


@pytest.mark.parametrize("split_k", [1, 2])
def test_inputs_are_not_modified(split_k):
    case = make_case(3, 256, 128, bias=True)
    before = [t.clone() for t in case]
    quant_linear_gemv(*case[:4], 128, case[4], block_m=2, split_k=split_k)
    for a, b in zip(case, before):
        assert torch.equal(a, b)


@pytest.mark.parametrize("split_k", [1, 2, 3, 5, 64])
def test_split_k_counts_bias_once(split_k):
    # x = 0 makes every partial sum 0, so y must be exactly the bias. Bias added by every K-slice
    # would give split_k * bias.
    x, qw, s, z, b = make_case(3, 512, 40, bias=True)
    y = quant_linear_gemv(torch.zeros_like(x), qw, s, z, 128, b, block_m=2, split_k=split_k)
    assert torch.equal(y, b.expand(3, -1))


def test_every_k_row_is_used_once():
    # One-hot rows of x pick out single rows of the dequantized weight, exactly (1 * w + zeros is
    # exact in fp32). A skipped, doubled or misplaced k-row, or a wrong group, gives a wrong row.
    from minserve.quant import dequantize_weight

    K, N = 640, 16                                   # 10 k-tiles of 64: uneven for split 3 and 4
    _, qw, s, z, _ = make_case(1, K, N)
    w = dequantize_weight(qw.cpu(), s.cpu(), z.cpu(), 128)
    eye = torch.eye(K, dtype=torch.float16, device=qw.device)[::37]   # 18 rows: ragged for block_m 8
    for block_m, split_k in ((8, 1), (4, 3), (2, 4), (8, 11)):
        y = quant_linear_gemv(eye, qw, s, z, 128, block_m=block_m, split_k=split_k).float().cpu()
        torch.testing.assert_close(y, w[::37].half().float(), rtol=0, atol=0)


@pytest.mark.parametrize("M,block_m,split_k", [(1, 1, 1), (3, 2, 1), (5, 4, 2), (8, 8, 3), (16, 8, 1), (16, 1, 4)])
def test_agrees_with_tensor_core_kernel(M, block_m, split_k):
    # Same math with a different rounding path (fp32 vs fp16 dequant, different add order), so not
    # bit-exact, but far tighter than the contract's 1% bar.
    x, qw, s, z, b = make_case(M, 1024, 96, bias=True, seed=M)
    base = quant_linear(x, qw, s, z, 128, b).float()
    y = quant_linear_gemv(x, qw, s, z, 128, b, block_m=block_m, split_k=split_k).float()
    assert (y - base).abs().max() <= 2e-3 * base.abs().max()


def test_repeat_calls_are_identical():
    case = make_case(5, 256, 64, bias=True)
    assert torch.equal(quant_linear_gemv(*case[:4], 128, case[4], block_m=4),
                       quant_linear_gemv(*case[:4], 128, case[4], block_m=4))


@pytest.mark.parametrize("kw", [{"block_m": 16}, {"block_m": 3}, {"block_k": 4}, {"block_n": 48},
                                {"block_k": 256}])
def test_bad_configs_are_rejected(kw):
    case = make_case(2, 256, 64)
    with pytest.raises(AssertionError):
        quant_linear_gemv(*case[:4], 128, **kw)
