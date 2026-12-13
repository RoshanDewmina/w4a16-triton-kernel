"""Milestone 1: the plain-PyTorch tiled version matches the engine's reference."""

import pytest
import torch

from conftest import assert_matches_ref, make_case
from triton_kernel import quant_linear_tiled


@pytest.mark.parametrize("M,K,N", [(1, 128, 128), (3, 1536, 256), (17, 256, 136), (64, 1536, 1536)])
@pytest.mark.parametrize("bias", [False, True])
def test_tiled_matches_reference(M, K, N, bias):
    x, qw, s, z, b = make_case(M, K, N, bias=bias)
    assert_matches_ref(quant_linear_tiled(x, qw, s, z, 128, b), x, qw, s, z, b)


@pytest.mark.parametrize("blocks", [(16, 16, 16), (16, 32, 32), (32, 64, 128), (64, 128, 64)])
def test_tile_sizes_do_not_change_the_answer(blocks):
    # Tiling only changes the order of work, not the math. If a block size changed the result,
    # there would be a bug in the index arithmetic.
    BM, BN, BK = blocks
    x, qw, s, z, b = make_case(37, 256, 200, bias=True)
    y = quant_linear_tiled(x, qw, s, z, 128, b, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
    assert_matches_ref(y, x, qw, s, z, b)
