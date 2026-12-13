"""Milestone 2: the W4A16 matmul as a Triton kernel (version 1, correctness first).

Computes y = x @ dequant(qweight) + bias for the format in serving-engine/KERNEL_INTERFACE.md.
Read tiled_reference.py first: this kernel is that file's inner loop, run in parallel, one
program per output tile.

Version 1 keeps things simple on purpose. Milestone 4 adds options, each off by default until a GPU
measurement shows it helps:
- unpack_once: load each int32 once and fan it out to its 8 weights, instead of loading it 8 times.
- split_k: cut K into split_k slices handled by separate programs, then add the partial sums. At small
  M the plain grid has too few programs to fill the GPU (for N = 256 and BLOCK_N = 64, only 4), so
  most of the chip would idle while one program walks all of K.
"""

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _w4a16_kernel(
    x_ptr, qw_ptr, s_ptr, z_ptr, b_ptr, y_ptr,       # pointers to the first element of each tensor
    M, N, K,
    stride_xm, stride_xk,                            # strides: how many elements to step per index
    stride_qk, stride_qn,
    stride_sg, stride_sn,
    stride_zg, stride_zn,
    stride_ym, stride_yn,
    GROUP_SIZE: tl.constexpr,                        # constexpr: baked in at compile time,
    HAS_BIAS: tl.constexpr,                          # so Triton can unroll and specialize
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    UNPACK_ONCE: tl.constexpr, SPLIT_K: tl.constexpr,
):
    # Which output tile is mine? The launch grid is (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N), SPLIT_K).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)        # which slice of K is mine; always 0 when SPLIT_K == 1

    # Row and column indices this program covers. These are vectors, not scalars:
    # every operation below works on a whole block at once.
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)            # [BM]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)            # [BN]
    offs_k = tl.arange(0, BLOCK_K)                              # [BK]
    mask_m = offs_m < M                                         # the last tile can stick out past M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)        # fp32 accumulator, lives in registers

    # Split-K: the K // BLOCK_K tiles are dealt out in contiguous runs, one run per K-slice. When
    # SPLIT_K == 1 this is the whole range. A slice past the end gets an empty loop and adds zeros.
    tiles_per_split = tl.cdiv(K // BLOCK_K, SPLIT_K)
    k_lo = pid_k * tiles_per_split * BLOCK_K
    k_hi = tl.minimum(k_lo + tiles_per_split * BLOCK_K, K)

    for k0 in range(k_lo, k_hi, BLOCK_K):
        k = k0 + offs_k                                          # [BK]; K % BLOCK_K == 0, so no k-mask

        # 1. Activations tile [BM, BK]. Rows past M read as 0, so they add nothing.
        a = tl.load(x_ptr + offs_m[:, None] * stride_xm + k[None, :] * stride_xk,
                    mask=mask_m[:, None], other=0.0)

        if UNPACK_ONCE:
            # 2+3 (milestone 4). Load the BK/8 packed rows once each: [BK/8, BN] int32.
            offs_p = k0 // 8 + tl.arange(0, BLOCK_K // 8)
            packed = tl.load(qw_ptr + offs_p[:, None] * stride_qk + offs_n[None, :] * stride_qn,
                             mask=mask_n[None, :], other=0)
            # Fan each int32 out to its 8 nibbles: [BK/8, 1, BN] >> [1, 8, 1] -> [BK/8, 8, BN].
            shifts = tl.arange(0, 8) * 4
            q = (packed[:, None, :] >> shifts[None, :, None]) & 0xF
            # Merge the first two axes. Element (p, i) lands on row 8*p + i, which is exactly k - k0,
            # because reshape keeps row-major order. Result: [BK, BN], same as the branch below.
            q = tl.reshape(q, (BLOCK_K, BLOCK_N))
        else:
            # 2. Packed weights [BK, BN]. Row k // 8 holds k's nibble; the 8 k's that share an int32
            #    load the same address, and the cache serves the repeats.
            packed = tl.load(qw_ptr + (k[:, None] // 8) * stride_qk + offs_n[None, :] * stride_qn,
                             mask=mask_n[None, :], other=0)

            # 3. Unpack: move k's nibble to the bottom, then keep only 4 bits. The int32 is signed,
            #    so >> copies the sign bit into the top; the & 0xF throws those copies away.
            q = (packed >> ((k[:, None] % 8) * 4)) & 0xF        # [BK, BN], values 0..15

        # 4. One quantization group covers this whole k-tile (BLOCK_K divides GROUP_SIZE),
        #    so one row of scales and zeros serves all BK rows.
        g = k0 // GROUP_SIZE
        s = tl.load(s_ptr + g * stride_sg + offs_n * stride_sn, mask=mask_n, other=0.0)   # [BN]
        z = tl.load(z_ptr + g * stride_zg + offs_n * stride_zn, mask=mask_n, other=0)     # [BN] uint8

        # Dequantize in registers, in the activation dtype (fp16 or bf16) so tensor cores take it.
        # q - z is a small integer (-15..15), exact in fp16; multiplying by s rounds once.
        w = (q - z[None, :].to(tl.int32)).to(s.dtype) * s[None, :]

        # 5. Tensor-core matmul on the tile, accumulating into fp32.
        acc = tl.dot(a, w, acc)

    if HAS_BIAS:
        # Only the first K-slice adds the bias, so it is counted exactly once. (HAS_BIAS is decided at
        # compile time; pid_k == 0 is an ordinary runtime branch.)
        if pid_k == 0:
            bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
            acc += bias[None, :].to(tl.float32)

    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    mask_y = mask_m[:, None] & mask_n[None, :]
    if SPLIT_K == 1:
        # Write the tile once. The mask stops the edge tiles from writing outside y.
        tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=mask_y)
    else:
        # Several programs own the same output tile, so plain stores would overwrite each other.
        # atomic_add makes each read-add-write indivisible. y here is a zeroed fp32 scratch buffer:
        # adding partial sums in fp32 keeps precision. The order of the adds is not fixed, so the
        # last bits can differ from run to run on a GPU (floating-point addition is not associative).
        tl.atomic_add(y_ptrs, acc, mask=mask_y)


def quant_linear(x, qweight, scales, qzeros, group_size=128, bias=None,
                 *, block_m=16, block_n=64, block_k=64, num_warps=4, num_stages=2,
                 unpack_once=False, split_k=1):
    """y = x @ dequant(W) + bias. Contract: serving-engine/KERNEL_INTERFACE.md v1."""
    assert x.dim() == 2, "the engine flattens x to [M, K] before calling"
    M, K = x.shape
    N = qweight.shape[1]
    assert qweight.dtype == torch.int32 and qweight.shape[0] * 8 == K, "qweight must be int32 [K//8, N]"
    assert scales.shape == qzeros.shape == (K // group_size, N)
    assert scales.dtype == x.dtype and qzeros.dtype == torch.uint8
    assert K % group_size == 0 and group_size % block_k == 0, "a k-tile must sit inside one group"
    for b in (block_m, block_n, block_k):
        # tl.arange needs powers of two, and tl.dot on a GPU needs every tile side to be at least 16.
        # (The CPU interpreter accepts smaller tiles, so without this a bad config would only fail on GPU.)
        assert b >= 16 and b & (b - 1) == 0, "block sizes must be powers of two, at least 16"
    # Pointer offsets like offs_m * stride are int32 inside the kernel. Past 2**31 elements they
    # would wrap around silently, so refuse such sizes instead (far beyond any real layer here).
    assert M * max(K, N) < 2**31 and K * N < 2**31, "tensor too large for int32 offsets"
    assert bias is None or (bias.shape == (N,) and bias.is_contiguous()), "the kernel reads bias with stride 1"
    if not x.is_cuda and os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError("CPU tensors need TRITON_INTERPRET=1 set before triton is imported")

    assert split_k >= 1
    if split_k == 1:
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)   # the only allocation, as the contract asks
        out = y
    else:
        # Split-K needs a zeroed fp32 buffer to add partial sums into, then one cast to x.dtype.
        # That is an extra M x N allocation the v1 contract does not allow, so split_k stays opt-in
        # until the GPU numbers justify asking the engine side for a contract change.
        out = torch.zeros((M, N), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n), split_k)
    _w4a16_kernel[grid](
        x, qweight, scales, qzeros, bias if bias is not None else out, out,
        M, N, K,
        x.stride(0), x.stride(1),
        qweight.stride(0), qweight.stride(1),
        scales.stride(0), scales.stride(1),
        qzeros.stride(0), qzeros.stride(1),
        out.stride(0), out.stride(1),
        GROUP_SIZE=group_size, HAS_BIAS=bias is not None,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        UNPACK_ONCE=unpack_once, SPLIT_K=split_k,
        num_warps=num_warps, num_stages=num_stages,
    )
    return y if split_k == 1 else out.to(x.dtype)
