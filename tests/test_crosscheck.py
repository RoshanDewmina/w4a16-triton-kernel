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
