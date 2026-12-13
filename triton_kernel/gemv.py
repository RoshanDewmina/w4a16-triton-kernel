"""Milestone 4d: a decode path for small M (1 to 16) that does not use tensor cores.

Same math and same format as kernel.py (serving-engine/KERNEL_INTERFACE.md v1). The one difference is
step 5: instead of tl.dot, each program multiplies and sums in fp32 on the ordinary CUDA cores.

Why try this: tl.dot needs every tile side to be at least 16, so at M = 1 kernel.py pads the
activation tile to 16 rows and the tensor cores do 16x the useful work. On a datacenter GPU that is
free, because decode waits on memory anyway. On a consumer GPU (RTX 5070) it may not be, and the GPU
measurement says kernel.py reaches only ~190 GB/s of the 672 GB/s available at M = 1. Without tl.dot,
BLOCK_M can be 1, so no work is wasted. Whether that is faster is a question for the GPU benchmark.
"""

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _w4a16_gemv_kernel(
    x_ptr, qw_ptr, s_ptr, z_ptr, b_ptr, y_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_qk, stride_qn,
    stride_sg, stride_sn,
    stride_zg, stride_zn,
    stride_ym, stride_yn,
    GROUP_SIZE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    # Same grid as kernel.py: (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N), SPLIT_K).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)            # [BM]; BM may be 1, no tl.dot here
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)            # [BN]
    offs_k = tl.arange(0, BLOCK_K)                              # [BK]
    offs_p = tl.arange(0, BLOCK_K // 8)                         # [BK/8]: packed rows in one k-tile
    shifts = tl.arange(0, 8) * 4                                # bit offset of nibble i is 4*i
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Split-K exactly as kernel.py: contiguous runs of k-tiles, one run per slice.
    tiles_per_split = tl.cdiv(K // BLOCK_K, SPLIT_K)
    k_lo = pid_k * tiles_per_split * BLOCK_K
    k_hi = tl.minimum(k_lo + tiles_per_split * BLOCK_K, K)

    for k0 in range(k_lo, k_hi, BLOCK_K):
        k = k0 + offs_k

        # 1. Activations [BM, BK], cast to fp32 right away: there is no tensor core to feed, and CUDA
        #    cores do fp32 multiply-add at full speed, so fp32 costs nothing and avoids fp16 rounding.
        a = tl.load(x_ptr + offs_m[:, None] * stride_xm + k[None, :] * stride_xk,
                    mask=mask_m[:, None], other=0.0).to(tl.float32)

        # 2. Packed weights, each int32 loaded once: [BK/8, BN]. This is the traffic that matters at
        #    small M, so no address is read twice.
        packed = tl.load(qw_ptr + (k0 // 8 + offs_p)[:, None] * stride_qk + offs_n[None, :] * stride_qn,
                         mask=mask_n[None, :], other=0)

        # 3. Fan each int32 out to its 8 nibbles, then merge axes so row 8*p + i is weight k0 + 8*p + i
        #    (reshape keeps row-major order). The & 0xF drops the sign bits that >> copies in.
        q = (packed[:, None, :] >> shifts[None, :, None]) & 0xF
        q = tl.reshape(q, (BLOCK_K, BLOCK_N))                   # [BK, BN], values 0..15

        # 4. One group covers the whole k-tile (BLOCK_K divides GROUP_SIZE), so one row of scales and
        #    zeros serves it. Dequantize straight to fp32, the dtype the multiply below runs in.
        g = k0 // GROUP_SIZE
        s = tl.load(s_ptr + g * stride_sg + offs_n * stride_sn, mask=mask_n, other=0.0).to(tl.float32)
        z = tl.load(z_ptr + g * stride_zg + offs_n * stride_zn, mask=mask_n, other=0).to(tl.int32)
        w = (q - z[None, :]).to(tl.float32) * s[None, :]        # [BK, BN]

        # 5. The GEMV step: broadcast to [BM, BK, BN], multiply, sum over k. This tensor lives in
        #    registers, so BM * BK * BN is the knob for register pressure: with 4 warps (128 threads)
        #    and the default 1 * 64 * 64, each thread holds 32 products. Larger BM wants smaller BK or BN.
        acc += tl.sum(a[:, :, None] * w[None, :, :], axis=1)

    if HAS_BIAS:
        # Only the first K-slice adds the bias, so it is counted once (same as kernel.py).
        if pid_k == 0:
            bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
            acc += bias[None, :].to(tl.float32)

    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    mask_y = mask_m[:, None] & mask_n[None, :]
    if SPLIT_K == 1:
        tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=mask_y)
    else:
        # Several programs share this tile: add into the zeroed fp32 buffer atomically (see kernel.py).
        tl.atomic_add(y_ptrs, acc, mask=mask_y)


def quant_linear_gemv(x, qweight, scales, qzeros, group_size=128, bias=None,
                      *, block_m=1, block_n=64, block_k=64, num_warps=4, num_stages=2, split_k=1):
    """y = x @ dequant(W) + bias without tensor cores. For decode (M <= 16), correct for any M >= 1.
    Contract: serving-engine/KERNEL_INTERFACE.md v1."""
    assert x.dim() == 2, "the engine flattens x to [M, K] before calling"
    M, K = x.shape
    N = qweight.shape[1]
    assert qweight.dtype == torch.int32 and qweight.shape[0] * 8 == K, "qweight must be int32 [K//8, N]"
    assert scales.shape == qzeros.shape == (K // group_size, N)
    assert scales.dtype == x.dtype and qzeros.dtype == torch.uint8
    assert K % group_size == 0 and group_size % block_k == 0, "a k-tile must sit inside one group"
    # tl.arange needs powers of two. With no tl.dot there is no minimum of 16, but BLOCK_K must cover
    # at least one packed int32 (8 weights), and BLOCK_M stays small to bound the [BM, BK, BN] product.
    for b in (block_m, block_n, block_k):
        assert b >= 1 and b & (b - 1) == 0, "block sizes must be powers of two"
    assert block_m <= 8, "block_m above 8 makes the [BM, BK, BN] product too big; use quant_linear"
    assert block_k >= 8, "a k-tile must hold at least one packed int32"
    assert M * max(K, N) < 2**31 and K * N < 2**31, "tensor too large for int32 offsets"
    assert bias is None or (bias.shape == (N,) and bias.is_contiguous()), "the kernel reads bias with stride 1"
    if not x.is_cuda and os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError("CPU tensors need TRITON_INTERPRET=1 set before triton is imported")

    assert split_k >= 1
    if split_k == 1:
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)   # the only allocation, as the contract asks
        out = y
    else:
        out = torch.zeros((M, N), device=x.device, dtype=torch.float32)   # fp32 scratch, as in kernel.py
    _launch(x, qweight, scales, qzeros, bias, out, group_size, block_m, block_n, block_k,
            num_warps, num_stages, split_k)
    return y if split_k == 1 else out.to(x.dtype)


def _launch(x, qweight, scales, qzeros, bias, out, group_size, block_m, block_n, block_k,
            num_warps, num_stages, split_k):
    """Run the kernel into a given output. Split out of the wrapper so a test can pass a view into a
    bigger buffer and check that the edge tiles write nothing outside it."""
    M, K = x.shape
    N = qweight.shape[1]
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n), split_k)
    _w4a16_gemv_kernel[grid](
        x, qweight, scales, qzeros, bias if bias is not None else out, out,
        M, N, K,
        x.stride(0), x.stride(1),
        qweight.stride(0), qweight.stride(1),
        scales.stride(0), scales.stride(1),
        qzeros.stride(0), qzeros.stride(1),
        out.stride(0), out.stride(1),
        GROUP_SIZE=group_size, HAS_BIAS=bias is not None,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        SPLIT_K=split_k,
        num_warps=num_warps, num_stages=num_stages,
    )
