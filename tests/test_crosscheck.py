"""Milestone 4 safety net: every kernel variant against two independent references.

Three kinds of check, from strongest to weakest:
1. Bit-exact: options that only change how data is loaded must give the identical output.
2. Two references: minserve's reference and a from-the-spec float64 one must agree, and the kernel
   must sit within the contract's 1% bar of both.
3. Randomized shapes: many small random (M, K, N), so edge cases nobody thought to list still get hit.
"""

import random

import numpy as np
import pytest
import torch

from conftest import DEVICE, assert_matches_ref, make_case
from independent_reference import quant_linear_spec, unpack_spec
from triton_kernel import quant_linear

# Each variant is a set of keyword arguments for quant_linear. "v1" is the baseline.
VARIANTS = {
    "v1": {},
    "unpack_once": {"unpack_once": True},
    "unpack_once_bk128": {"unpack_once": True, "block_k": 128},
    "unpack_once_bk16": {"unpack_once": True, "block_k": 16},
    "split2": {"split_k": 2},
    "split3": {"split_k": 3},          # K // BLOCK_K often not divisible by 3: uneven slices
    "split16": {"split_k": 16},        # usually more slices than k-tiles: some slices are empty
    "split4_unpack_once": {"split_k": 4, "unpack_once": True},
}


def random_shapes(n, seed):
    """Small random legal shapes: K a multiple of 128, N a multiple of 8, M anywhere from 1 to 70."""
    rng = random.Random(seed)
    return [(rng.randint(1, 70), 128 * rng.randint(1, 4), 8 * rng.randint(1, 40)) for _ in range(n)]


def test_the_two_references_agree():
    # Check the checkers first: minserve's unpack and dequant must match the from-the-spec version.
    from minserve.quant import dequantize_weight, unpack_int4

    for M, K, N in random_shapes(5, seed=1):
        x, qw, s, z, b = make_case(M, K, N, bias=True, seed=M)
        assert np.array_equal(unpack_int4(qw.cpu()).numpy(), unpack_spec(qw))
        ref = (x.float().cpu() @ dequantize_weight(qw.cpu(), s.cpu(), z.cpu(), 128) + b.float().cpu()).numpy()
        spec = quant_linear_spec(x, qw, s, z, 128, b)
        assert np.abs(ref - spec).max() <= 1e-4 * np.abs(spec).max()


@pytest.mark.parametrize("name", [v for v in VARIANTS if v != "v1" and "split" not in v])
@pytest.mark.parametrize("M,K,N", random_shapes(8, seed=2) + [(1, 128, 8), (16, 256, 64), (17, 384, 72)])
def test_load_only_options_are_bit_exact(name, M, K, N):
    # unpack_once changes where the bits are read from, not any arithmetic, so with the same tile
    # sizes the output must be identical, not just close.
    case = make_case(M, K, N, bias=True, seed=K + N)
    kw = VARIANTS[name]
    base = quant_linear(*case[:4], 128, case[4], block_k=kw.get("block_k", 64))
    assert torch.equal(quant_linear(*case[:4], 128, case[4], **kw), base)


@pytest.mark.parametrize("name", list(VARIANTS))
@pytest.mark.parametrize("M,K,N", random_shapes(10, seed=3))
def test_variants_against_both_references(name, M, K, N):
    x, qw, s, z, b = make_case(M, K, N, bias=(M % 2 == 0), seed=M * 7 + N)
    y = quant_linear(x, qw, s, z, 128, b, **VARIANTS[name])
    assert_matches_ref(y, x, qw, s, z, b)                       # reference 1: minserve
    spec = quant_linear_spec(x, qw, s, z, 128, b)               # reference 2: from the spec
    err = np.abs(y.cpu().double().numpy() - spec).max()
    assert err <= 1e-2 * np.abs(spec).max(), f"{name}: {err:.3e} off the spec reference"


@pytest.mark.parametrize("name", list(VARIANTS))
def test_extreme_codes_and_zero_points(name):
    # Hand-built packed words that hit every corner: nibbles 0 and 15 everywhere (so sign bits set),
    # zero points at both ends of their range, and scales spanning four orders of magnitude.
    K, N, M = 256, 72, 5
    g = torch.Generator().manual_seed(0)
    codes = torch.tensor([0x00000000, 0xFFFFFFFF, 0x0F0F0F0F, 0xF0F0F0F0, 0x76543210, 0x89ABCDEF],
                         dtype=torch.int64)
    pick = torch.randint(0, len(codes), (K // 8, N), generator=g)
    qw = ((codes[pick] + 2**31) % 2**32 - 2**31).to(torch.int32)          # reinterpret as signed int32
    z = torch.randint(0, 2, (K // 128, N), generator=g).to(torch.uint8) * 15   # zeros are 0 or 15
    s = (10.0 ** torch.randint(-3, 1, (K // 128, N), generator=g).float()).half()
    x = torch.randn(M, K, generator=g).half()
    to = lambda t: t.to(DEVICE)
    y = quant_linear(to(x), to(qw), to(s), to(z), 128, **VARIANTS[name])
    assert_matches_ref(y, to(x), to(qw), to(s), to(z), None)
    spec = quant_linear_spec(x, qw, s, z, 128)
    assert np.abs(y.cpu().double().numpy() - spec).max() <= 1e-2 * np.abs(spec).max()


@pytest.mark.parametrize("name", list(VARIANTS))
def test_strided_x_view(name):
    # The kernel walks x with its strides, so a non-contiguous view must work too. Here x is every
    # other row of a bigger tensor (row stride 2K).
    big, qw, s, z, b = make_case(10, 256, 40, bias=True)
    x = big[::2]
    assert not x.is_contiguous()
    assert_matches_ref(quant_linear(x, qw, s, z, 128, b, **VARIANTS[name]), x, qw, s, z, b)


def test_repeat_calls_are_identical():
    case = make_case(7, 256, 64, bias=True)
    assert torch.equal(quant_linear(*case[:4], 128, case[4]), quant_linear(*case[:4], 128, case[4]))


@pytest.mark.parametrize("split_k", [2, 3, 5, 64])
def test_split_k_counts_bias_once(split_k):
    # With x = 0 every partial sum is 0, so y must equal the bias exactly. If every K-slice added the
    # bias, y would be split_k * bias and this would fail loudly.
    x, qw, s, z, b = make_case(3, 512, 40, bias=True)
    y = quant_linear(torch.zeros_like(x), qw, s, z, 128, b, split_k=split_k)
    assert torch.equal(y, b.expand(3, -1))


@pytest.mark.parametrize("split_k", [2, 4, 7])
def test_split_k_matches_no_split_closely(split_k):
    # Same math, different order of additions, so not bit-exact; it should still be far tighter than
    # the contract's 1% bar.
    case = make_case(5, 1024, 96, bias=True, seed=11)
    base = quant_linear(*case[:4], 128, case[4]).float()
    y = quant_linear(*case[:4], 128, case[4], split_k=split_k).float()
    assert (y - base).abs().max() <= 2e-3 * base.abs().max()


def test_split_k_covers_every_k_tile_once():
    # Put a 1 on a single input channel k and zeros elsewhere: y then equals row k of the dequantized
    # weight. Any k-tile skipped or counted twice by the slicing would show up as a wrong row.
    from minserve.quant import dequantize_weight

    K, N = 640, 16                     # 10 k-tiles of 64: uneven for split 3 and 4
    _, qw, s, z, _ = make_case(1, K, N)
    w = dequantize_weight(qw.cpu(), s.cpu(), z.cpu(), 128)          # [K, N] fp32
    eye = torch.eye(K, dtype=torch.float16, device=qw.device)[::37]   # 18 one-hot rows spread over K
    for split_k in (1, 3, 4, 10, 11):
        y = quant_linear(eye, qw, s, z, 128, split_k=split_k).float().cpu()
        torch.testing.assert_close(y, w[::37].half().float(), rtol=0, atol=0)
