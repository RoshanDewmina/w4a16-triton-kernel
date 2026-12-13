"""Milestone 2: the Triton kernel matches the engine's reference on the contract's shapes.

On a machine without a GPU this runs in Triton's interpreter, which is exact but slow, so the
largest cases are skipped there and run once a GPU is available. bf16 also needs a GPU: the
interpreter works through NumPy, which has no bf16, and returns garbage for it.
"""

import pytest
import torch

from conftest import DEVICE, assert_matches_ref, make_case
from test_crosscheck import VARIANTS
from triton_kernel import quant_linear

ON_GPU = DEVICE == "cuda"

# (K, N) pairs and M values from KERNEL_INTERFACE.md v1.
SHAPES = [(128, 128), (1536, 1536), (1536, 256), (1536, 8960), (8960, 1536), (2048, 8192)]
MS = [1, 3, 16, 64, 257, 2048]

# The interpreter runs one program at a time, a few milliseconds per k-step. Above this many
# (program, k-step) pairs a case takes more than ~15 s on CPU, so it waits for the GPU.
CPU_BUDGET = 4000


def interpreter_steps(M, K, N, bm=16, bn=64, bk=64):
    return -(-M // bm) * -(-N // bn) * (K // bk)


@pytest.mark.parametrize("K,N", SHAPES)
@pytest.mark.parametrize("M", MS)
def test_contract_shapes_fp16(M, K, N):
    if not ON_GPU and interpreter_steps(M, K, N) > CPU_BUDGET:
        pytest.skip("too slow for the CPU interpreter; runs on GPU")
    x, qw, s, z, b = make_case(M, K, N, bias=(M % 2 == 1))   # odd M also exercises the bias path
    assert_matches_ref(quant_linear(x, qw, s, z, 128, b), x, qw, s, z, b)


@pytest.mark.skipif(not ON_GPU, reason="the interpreter has no bf16 support; runs on GPU")
@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("K,N", SHAPES)
@pytest.mark.parametrize("M", [1, 16, 257])
def test_contract_shapes_bf16(M, K, N, variant):
    x, qw, s, z, b = make_case(M, K, N, dtype=torch.bfloat16, bias=True)
    assert_matches_ref(quant_linear(x, qw, s, z, 128, b, **VARIANTS[variant]), x, qw, s, z, b)


def test_ragged_n_uses_masks():
    # N = 136 is a legal width (multiple of 8) but not a multiple of BLOCK_N = 64, so the last
    # column tile is mostly outside the matrix. Masks must stop it reading or writing out of bounds.
    x, qw, s, z, b = make_case(5, 256, 136, bias=True)
    assert_matches_ref(quant_linear(x, qw, s, z, 128, b), x, qw, s, z, b)


# (16, 128, 128) with 2 pipeline stages needs 102400 bytes of shared memory, just over the 101376 an
# RTX 5070 (and other consumer GPUs) allows per block, so the big tile runs with 1 stage here. A
# different tile shape that does not fit is a resource limit, not a wrong answer.
@pytest.mark.parametrize("bm,bn,bk,stages",
                         [(16, 32, 32, 2), (16, 128, 128, 1), (16, 128, 64, 2), (32, 64, 64, 2), (64, 16, 16, 2)])
def test_block_sizes_do_not_change_the_answer(bm, bn, bk, stages):
    x, qw, s, z, b = make_case(37, 256, 200, bias=True)
    y = quant_linear(x, qw, s, z, 128, b, block_m=bm, block_n=bn, block_k=bk, num_stages=stages)
    assert_matches_ref(y, x, qw, s, z, b)


def test_inputs_are_not_modified():
    case = make_case(3, 256, 128, bias=True)
    before = [t.clone() for t in case]
    quant_linear(*case[:4], 128, case[4])
    for a, b in zip(case, before):
        assert torch.equal(a, b)


def test_high_nibble_sign_trap():
    # Force every weight to quantize to 15, so nibble 7 of each int32 is 0xF and the int32 is
    # negative. Without the & 0xF after the shift, those weights would come back as -1, not 15.
    from minserve.quant import quantize_weight

    K, N = 128, 64
    w = torch.full((N, K), 0.02, dtype=torch.float16)
    w[:, 0] = -0.01   # a negative value makes the group asymmetric, so the zero point is not 0
    qw, s, z = quantize_weight(w, 128)
    assert (qw < 0).all(), "test setup: every packed word should have its sign bit set"
    x = torch.randn(2, K, dtype=torch.float16)
    to = lambda t: t.to(DEVICE)
    assert_matches_ref(quant_linear(to(x), to(qw), to(s), to(z), 128), to(x), to(qw), to(s), to(z), None)
