"""Milestone 1: the kernel's algorithm written as plain PyTorch loops.

Read this file before kernel.py. It does exactly what the Triton kernel does, tile by tile, but in
Python you can step through with a debugger. Each (m0, n0) pair of the two outer loops is one Triton
"program"; the k0 loop is the loop that runs inside each program.

It is slow (Python loops over tiles). It exists to teach the structure, and the tests check it against
the engine's `quant_linear_ref`, so if this matches and the kernel matches, both are right.
"""

import torch


def quant_linear_tiled(x, qweight, scales, qzeros, group_size=128, bias=None,
                       BLOCK_M=16, BLOCK_N=32, BLOCK_K=32):
    """y = x @ dequant(qweight) + bias, computed one [BLOCK_M, BLOCK_N] output tile at a time.

    x: [M, K]   qweight: [K//8, N] int32   scales: [K//G, N]   qzeros: [K//G, N] uint8
    """
    M, K = x.shape
    N = qweight.shape[1]
    # One k-tile must sit inside one quantization group, so the whole tile shares one row of
    # scales and zeros. That is why BLOCK_K has to divide the group size.
    assert group_size % BLOCK_K == 0 and K % group_size == 0

    y = torch.empty(M, N, dtype=x.dtype, device=x.device)

    for m0 in range(0, M, BLOCK_M):          # grid axis 0 in the kernel: tl.program_id(0)
        for n0 in range(0, N, BLOCK_N):      # grid axis 1 in the kernel: tl.program_id(1)
            m1, n1 = min(m0 + BLOCK_M, M), min(n0 + BLOCK_N, N)  # slicing stands in for masks

            # fp32 accumulator: K can be thousands long, and summing that many fp16 products
            # in fp16 would lose precision. Tensor cores do the same (fp16 in, fp32 accumulate).
            acc = torch.zeros(m1 - m0, n1 - n0, dtype=torch.float32, device=x.device)

            for k0 in range(0, K, BLOCK_K):
                k = torch.arange(k0, k0 + BLOCK_K, device=x.device)        # the K indices of this tile

                a = x[m0:m1, k0:k0 + BLOCK_K]                               # [BM, BK] activations

                # Each int32 row holds 8 consecutive k's, so row k // 8 is loaded once per k.
                # (The kernel's first version does the same and lets the cache absorb the repeats.)
                packed = qweight[k // 8, n0:n1]                              # [BK, BN] int32
                shift = ((k % 8) * 4)[:, None]                               # which nibble each k is in
                q = (packed >> shift) & 0xF                                  # & 0xF undoes sign extension

                g = k0 // group_size                                         # one group per tile
                s = scales[g, n0:n1]                                         # [BN]
                z = qzeros[g, n0:n1].to(torch.int32)                         # [BN]

                # Dequantize in the activation dtype, the way the kernel hands fp16 to tensor cores.
                w = (q - z[None, :]).to(x.dtype) * s[None, :]               # [BK, BN]

                acc += a.float() @ w.float()                                 # tl.dot(a, w, acc)

            if bias is not None:
                acc += bias[n0:n1].float()[None, :]
            y[m0:m1, n0:n1] = acc.to(x.dtype)

    return y
