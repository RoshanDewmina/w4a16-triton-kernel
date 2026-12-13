"""Milestone 4c: choose block sizes per call, from a tuned table if there is one, else from rules of thumb.

    from triton_kernel.configs import quant_linear_auto, pick_config
    y = quant_linear_auto(x, qweight, scales, qzeros)       # same answer as quant_linear, better tiles

Why this file exists: the first GPU run (RTX 5070) used one tile shape, BM16 BN64 BK64, for every M.
That tile is good for decode (M <= 16) but wastes the GPU at large M, where the kernel lost to fp16
cuBLAS. No single tile is best everywhere, so we pick one per (M, K, N).

Where the choice comes from, in order:
1. A tuned table: the JSON that bench/sweep.py writes after timing many configs on a real GPU. Pass it
   as `table` (a dict or a path), or point the W4A16_TUNED environment variable at the file.
2. Otherwise, hand-written defaults (heuristic_config below), which are educated guesses, not
   measurements.

One rule holds for the defaults: they never use split_k > 1. Split-K makes several programs add into
the same output tile, so the wrapper allocates an extra zeroed fp32 buffer of size M x N and then casts
it. The engine's v1 contract (KERNEL_INTERFACE.md) allows only the output allocation, so split-K may
only come from a tuned table, where a GPU measurement shows it is worth asking for a contract change.
So allow_split_k defaults to False, which keeps every call inside the v1 contract; pass True to let
a tuned table choose split-K (the benchmark does, to measure what a contract change would buy).
"""

import functools
import json
import math
import os
from pathlib import Path

from .kernel import quant_linear

# The M values the sweep measures. A call with another M uses the next bucket up, because a tile that
# is good for a slightly larger M wastes little, while one tuned for a smaller M may have too few rows.
BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 2048)

# Shared memory per block on the RTX 5070 (sm_120), the largest a kernel may ask for: 99 KB.
SMEM_LIMIT_BYTES = 101376
# The defaults must stay below 96 KB of estimated use. The estimate is rough, so we keep a margin
# under the hard limit instead of aiming for it.
SMEM_BUDGET_BYTES = 96 * 1024

# The current defaults of quant_linear. They measured 1.4 to 1.6x over fp16 at M <= 16, so the
# heuristic keeps them there.
DEFAULT_KWARGS = dict(block_m=16, block_n=64, block_k=64, num_warps=4, num_stages=2,
                      unpack_once=False, split_k=1)


def next_pow2(n):
    """Smallest power of two that is at least n (and at least 1)."""
    return 1 << max(0, int(n) - 1).bit_length()


def bucket_for(M, buckets=BUCKETS):
    """Round M up to the next bucket. Past the largest bucket, use the largest, the closest we have."""
    for b in sorted(buckets):
        if M <= b:
            return b
    return max(buckets)


def estimate_smem_bytes(block_m, block_n, block_k, num_stages, unpack_once=False, elt_bytes=2):
    """Rough shared memory a quant_linear config needs, in bytes.

    Triton keeps in shared memory the tiles it loads ahead of time (software pipelining) and the
    dequantized weight tile that tl.dot reads. We count:
    - per buffered stage: the activation tile [BM, BK] plus the packed weight tile. Without
      unpack_once the packed tile is [BK, BN] int32 (each int32 is loaded 8 times, once per k row);
      with it, [BK/8, BN] int32, 8 times smaller.
    - once: the dequantized weight tile [BK, BN] in the activation dtype, the operand of tl.dot.
    num_stages = S keeps S - 1 loads in flight, so S - 1 buffers (at least one).

    This model reproduces the one number we have measured: (BM16, BN128, BK128, 2 stages) asked for
    102400 bytes on the RTX 5070 and failed. One data point is not a proof, so treat this as a guide
    for pruning and for keeping the defaults safe; the sweep still catches real failures.
    """
    a_tile = block_m * block_k * elt_bytes
    packed = block_k * block_n * 4 if not unpack_once else (block_k // 8) * block_n * 4
    dot_operand = block_k * block_n * elt_bytes
    return max(1, num_stages - 1) * (a_tile + packed) + dot_operand


def gemv_values_per_thread(block_m, block_n, block_k, num_warps):
    """The GEMV kernel builds a [BM, BK, BN] product in registers. Divided over all threads, this is
    how many values each thread holds. Past a few hundred, registers spill to slow memory."""
    return block_m * block_k * block_n // (32 * num_warps)


def _is_pow2(b):
    return isinstance(b, int) and b >= 1 and b & (b - 1) == 0


# The keyword options each kernel accepts. gemv has no unpack_once: it always loads each int32 once.
OPTIONS = {
    "quant_linear": {"block_m", "block_n", "block_k", "num_warps", "num_stages", "unpack_once", "split_k"},
    "quant_linear_gemv": {"block_m", "block_n", "block_k", "num_warps", "num_stages", "split_k"},
}


def check_config(impl, kwargs, group_size=128):
    """Raise ValueError if quant_linear or quant_linear_gemv would reject these options.

    This mirrors the asserts in kernel.py and gemv.py, so a bad table entry is caught here, where we
    can fall back to a default, instead of inside the kernel call, where it would crash the caller.
    """
    if impl not in OPTIONS:
        raise ValueError(f"unknown impl {impl!r}")
    unknown = set(kwargs) - OPTIONS[impl]
    if unknown:
        # Passing an option the function does not take would raise TypeError inside the call.
        raise ValueError(f"{impl} does not take {sorted(unknown)}")
    bm, bn, bk = kwargs.get("block_m", 16), kwargs.get("block_n", 64), kwargs.get("block_k", 64)
    if impl == "quant_linear":
        # tl.arange needs powers of two, and tl.dot needs every tile side to be at least 16.
        if not all(_is_pow2(b) and b >= 16 for b in (bm, bn, bk)):
            raise ValueError(f"quant_linear blocks must be powers of two >= 16, got {bm, bn, bk}")
    elif impl == "quant_linear_gemv":
        # No tl.dot, so no minimum of 16; BK must hold one packed int32, and BM stays small.
        if not all(_is_pow2(b) for b in (bm, bn, bk)) or bm > 8 or bk < 8:
            raise ValueError(f"gemv blocks must be powers of two, block_m <= 8, block_k >= 8, got {bm, bn, bk}")
    # One k-tile must sit inside one quantization group, so one row of scales serves the whole tile.
    if group_size % bk != 0:
        raise ValueError(f"block_k {bk} must divide group_size {group_size}")
    if kwargs.get("split_k", 1) < 1 or kwargs.get("num_warps", 4) < 1 or kwargs.get("num_stages", 2) < 1:
        raise ValueError(f"split_k, num_warps and num_stages must be at least 1, got {kwargs}")


def heuristic_config(M, K, N):
    """Defaults when there is no tuned table. Guesses, to be replaced by sweep results.

    K and N are accepted so the signature matches the table lookup, but the guesses depend on M only:
    M decides whether the kernel waits on memory (small M) or on arithmetic (large M).
    """
    kw = dict(DEFAULT_KWARGS)
    if M <= 16:
        # Decode: the weights dominate the traffic. The current defaults measured well here.
        return "quant_linear", kw
    if M <= 64:
        # A 16-row tile would make each program re-read the same weights for every 16 rows of x.
        # A taller tile reads them once for 32 or 64 rows, without padding much past M.
        kw["block_m"] = 32 if M <= 32 else 64
        return "quant_linear", kw
    # Large M (prefill): the work is mostly arithmetic now, so bigger tiles give the tensor cores
    # more to do per load, and more warps and stages keep them fed.
    kw.update(block_m=64, block_n=128, block_k=64, num_warps=8, num_stages=3)
    # More stages means more tiles held in shared memory at once. If the estimate goes over the
    # budget, drop stages until it fits, because a config that does not fit fails to launch at all.
    while kw["num_stages"] > 1 and estimate_smem_bytes(
            kw["block_m"], kw["block_n"], kw["block_k"], kw["num_stages"], kw["unpack_once"]) >= SMEM_BUDGET_BYTES:
        kw["num_stages"] -= 1
    return "quant_linear", kw


@functools.lru_cache(maxsize=8)
def _load_table_file(path):
    # Cached so that a call per layer per step does not re-read the file. Keyed by path, so a new
    # file name loads fresh; overwriting the same file in a running process needs a restart.
    return json.loads(Path(path).read_text())


def load_table(table=None):
    """Return the tuned table as a dict, or None. Accepts a dict, a path, or None (then W4A16_TUNED)."""
    if isinstance(table, dict):
        return table
    if table is None:
        table = os.environ.get("W4A16_TUNED") or None
        if table is None:
            return None
    # A path that was asked for but does not exist is an error, not a silent fallback: otherwise a
    # typo in W4A16_TUNED would quietly run the untuned defaults and the numbers would mislead.
    return _load_table_file(str(Path(table).resolve()))


def _closest_shape(table, K, N):
    """The table key "K,N" for this shape, or the measured shape closest in size (K * N)."""
    shapes = {}
    for key, entries in table.items():
        if key.startswith("_") or not isinstance(entries, dict) or not entries:
            continue                                   # "_meta" and empty shapes hold no configs
        k, n = (int(v) for v in key.split(","))
        shapes[key] = (k, n)
    if not shapes:
        return None
    if f"{K},{N}" in shapes:
        return f"{K},{N}"
    # Compare sizes on a log scale, so "twice as big" and "half as big" count as equally far.
    return min(shapes, key=lambda key: abs(math.log(shapes[key][0] * shapes[key][1]) - math.log(K * N)))


def lookup(table, M, K, N, allow_split_k=True):
    """The table entry for (M, K, N) as (impl, kwargs), or None if the table has nothing usable."""
    key = _closest_shape(table, K, N)
    if key is None:
        return None
    entries = table[key]
    bucket = bucket_for(M, [int(b) for b in entries])
    entry = entries[str(bucket)]
    if not allow_split_k and entry.get("kwargs", {}).get("split_k", 1) > 1:
        # The fastest config needs the fp32 scratch buffer. The sweep also stores the fastest one
        # without it, for callers that must keep the v1 contract.
        entry = entry.get("contract_safe")
        if entry is None:
            return None
    return entry["impl"], dict(entry["kwargs"])


def get_impl(name):
    """The kernel function for an impl name, or None if it is not available in this checkout."""
    if name == "quant_linear":
        return quant_linear
    if name == "quant_linear_gemv":
        try:
            from .gemv import quant_linear_gemv     # optional: a separate decode path
        except ImportError:
            return None
        return quant_linear_gemv
    return None


def pick_config(M, K, N, table=None, *, group_size=128, allow_split_k=False):
    """Return (impl_name, kwargs) for a call with x of shape [M, K] and an N-wide output.

    Uses the tuned table if one is given or W4A16_TUNED names one, else heuristic_config. A table
    entry that this checkout cannot run (unknown impl, or options the kernel would reject) falls back
    to the defaults, so a stale table slows things down at worst instead of crashing.
    """
    tuned = load_table(table)
    if tuned is not None:
        found = lookup(tuned, M, K, N, allow_split_k)
        if found is not None:
            impl, kwargs = found
            try:
                check_config(impl, kwargs, group_size)
                if get_impl(impl) is not None:
                    return impl, kwargs
            except ValueError:
                pass
    return heuristic_config(M, K, N)


def quant_linear_auto(x, qweight, scales, qzeros, group_size=128, bias=None, table=None,
                      *, allow_split_k=False):
    """y = x @ dequant(W) + bias, with the kernel and tile sizes chosen by pick_config.

    Same inputs, output and contract as quant_linear (KERNEL_INTERFACE.md v1), except that with
    allow_split_k=True a tuned table may choose split_k > 1 (see the top of this file).
    """
    M, K = x.shape
    N = qweight.shape[1]
    impl, kwargs = pick_config(M, K, N, table, group_size=group_size, allow_split_k=allow_split_k)
    return get_impl(impl)(x, qweight, scales, qzeros, group_size, bias, **kwargs)
