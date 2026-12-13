"""A second reference, written from the spec in KERNEL_INTERFACE.md without reusing minserve's code.

Why a second one: if the engine's reference and the kernel shared a misreading of the spec, they would
agree with each other and both be wrong. This one does the bit unpacking with plain Python integers and
the math in float64 NumPy, so it shares no code and no rounding with either.
"""

import numpy as np


def unpack_spec(qweight):
    """[K//8, N] int32 -> [K, N] ints 0..15, one Python int at a time, straight from the spec:
    weight k = 8p + i sits in bits 4i .. 4i+3 of qweight[p, n]."""
    qw = qweight.cpu().numpy().astype(np.int64) & 0xFFFFFFFF      # as unsigned 32-bit words
    P, N = qw.shape
    q = np.empty((P * 8, N), dtype=np.int64)
    for p in range(P):
        for i in range(8):
            q[8 * p + i] = (qw[p] >> (4 * i)) & 0xF
    return q


def quant_linear_spec(x, qweight, scales, qzeros, group_size=128, bias=None):
    """float64 result of x @ ((q - z) * s) + bias, as a NumPy array."""
    q = unpack_spec(qweight)
    K = q.shape[0]
    g = np.arange(K) // group_size
    s = scales.cpu().double().numpy()[g]
    z = qzeros.cpu().numpy().astype(np.int64)[g]
    w = (q - z).astype(np.float64) * s
    y = x.cpu().double().numpy() @ w
    if bias is not None:
        y = y + bias.cpu().double().numpy()[None, :]
    return y
