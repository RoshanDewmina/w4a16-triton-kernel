"""Milestone 4c: find the best kernel config per (shape, M) by timing many of them on the GPU.

    python bench/sweep.py                        # all contract shapes and M values, stops at 40 minutes
    python bench/sweep.py --quick                # 2 shapes, M in {1, 16, 256}: a check that it all works
    python bench/sweep.py --dry-run              # print the plan and the time estimate; needs no GPU
    python bench/sweep.py --cpu-smoke            # 2 tiny configs in Triton's interpreter; needs no GPU

Writes results/<gpu>_sweep.csv (one row per config tried, including the ones that failed) and
results/<gpu>_tuned.json, the table that triton_kernel/configs.py reads (set W4A16_TUNED to its path).

Why a search and not the whole grid: every option multiplies the count. 4 BM x 4 BN x 3 BK x 2 warps
x 4 stages x 2 unpack x 4 split-K is 3072 configs per (shape, M), and with 55 (shape, M) pairs that is
days of GPU time. So the search goes in phases, each fixing what the one before found:
1. tiles: every legal (BM, BN, BK, unpack_once) at 4 warps and 2 stages, plus the current default.
2. pipelining: the best few tiles from phase 1 with every num_warps and num_stages.
3. split-K: the best config so far with split_k 2, 4 and 8, only at M <= 64 and only where each
   K-slice still gets at least 2 k-tiles (more slices than that just add empty programs).
The decode path quant_linear_gemv (triton_kernel/gemv.py, if it imports) gets the same phases at M <= 16.
Configs whose estimated shared memory is over the GPU's limit are skipped before compiling; anything
else that fails to compile or launch is recorded as 'oom' or 'error' and the search moves on.

Timing is triton.testing.do_bench, as in bench.py: it warms up, flushes L2 before each run and times
with CUDA events. warmup and rep are shorter than bench.py's (10 and 40 ms against 25 and 100) so the
sweep fits its budget; the winners are worth re-timing with bench.py.
"""

import os
import sys

# The interpreter must be chosen before triton is imported anywhere, so this check comes first.
if "--cpu-smoke" in sys.argv:
    os.environ["TRITON_INTERPRET"] = "1"

import argparse          # noqa: E402
import csv               # noqa: E402
import json              # noqa: E402
import time              # noqa: E402
from pathlib import Path  # noqa: E402

import torch                         # noqa: E402
import torch.nn.functional as F      # noqa: E402
import triton                        # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), os.environ.get("MINSERVE_PATH", str(ROOT.parent / "serving-engine"))]
from triton_kernel.configs import (  # noqa: E402
    DEFAULT_KWARGS, SMEM_LIMIT_BYTES, check_config, estimate_smem_bytes, gemv_values_per_thread, next_pow2,
)
from triton_kernel.kernel import quant_linear  # noqa: E402

try:
    from triton_kernel.gemv import quant_linear_gemv  # noqa: E402
    GEMV_IMPORT_ERROR = None
except Exception as e:  # noqa: BLE001  (a half-written gemv.py must not stop the main sweep)
    quant_linear_gemv = None
    GEMV_IMPORT_ERROR = f"{type(e).__name__}: {e}"

SHAPES = [(1536, 1536), (1536, 256), (1536, 8960), (8960, 1536), (2048, 8192)]  # (K, N), the contract's
MS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 2048]
G = 128
QL, GV = "quant_linear", "quant_linear_gemv"
IMPLS = {QL: quant_linear, GV: quant_linear_gemv}
KEYS = ("block_m", "block_n", "block_k", "num_warps", "num_stages", "unpack_once", "split_k")

# The RTX 5070, used for planning when there is no GPU to ask (--dry-run).
DEFAULT_SMS = 48

# Rough costs for the time estimate, in seconds. Compiling a new config takes about a second of CPU
# (LLVM, then ptxas); Triton caches it on disk, so a second sweep on the same machine is much faster.
COMPILE_S = 1.0
OVERHEAD_S = 0.03      # Python, the correctness check, and do_bench's own runtime estimate


# ---------------------------------------------------------------------------------------------------
# The search space
# ---------------------------------------------------------------------------------------------------

def cfg(**kw):
    """A full config: every option spelled out, so two equal configs compare equal."""
    out = dict(DEFAULT_KWARGS)
    out.update(kw)
    return out


def fits(impl, c, smem_limit):
    """Skip configs that cannot work, before spending a compile on them."""
    if impl == QL:
        # Allow the estimate to run a little over: it is rough, and a config that really does not fit
        # only costs one failed compile, recorded as 'oom'.
        return estimate_smem_bytes(c["block_m"], c["block_n"], c["block_k"], c["num_stages"],
                                   c["unpack_once"]) <= smem_limit * 1.05
    # The GEMV keeps a [BM, BK, BN] product in registers; past 256 values per thread it spills.
    return gemv_values_per_thread(c["block_m"], c["block_n"], c["block_k"], c["num_warps"]) <= 256


def ql_block_ms(M):
    # A tile much taller than M pads with rows that do no useful work, so BM stays at most twice the
    # rounded-up M. At M <= 16 even that is pure waste (the 16-row minimum already pads), so BM is 16.
    # A tile much shorter than M re-reads the same weights for every BM rows, so at large M the
    # smallest tiles are skipped: BM at least M/4, up to 64.
    cap = 16 if M <= 16 else next_pow2(M) * 2
    lo = max(16, min(64, next_pow2(M) // 4))
    return [b for b in (16, 32, 64, 128) if lo <= b <= cap]


def gemv_block_ms(M):
    # gemv's BM goes up to 8 and never above the rounded-up M. Only the largest two are tried: a
    # smaller BM means more programs each re-reading the same weights, which is the cost at small M.
    top = min(8, next_pow2(M))
    return sorted({top, max(1, top // 2)})


def phase1(impl, M, smem_limit):
    """Tile shapes at a fixed 4 warps and 2 stages."""
    out = []
    if impl == QL:
        out.append(cfg())                   # the current default, so the gain over it is measured
        for bm in ql_block_ms(M):
            for bn in (32, 64, 128, 256):
                for bk in (32, 64, 128):
                    for unpack in (False, True):
                        out.append(cfg(block_m=bm, block_n=bn, block_k=bk, unpack_once=unpack))
    else:
        for bm in gemv_block_ms(M):
            for bn in (32, 64, 128, 256):
                for bk in (32, 64, 128):
                    out.append(cfg(block_m=bm, block_n=bn, block_k=bk))
    return dedupe(c for c in out if fits(impl, c, smem_limit))


def phase2(impl, best_tiles, smem_limit):
    """num_warps and num_stages for each of the best tile shapes."""
    warps, stages = ((4, 8), (1, 2, 3, 4)) if impl == QL else ((2, 4, 8), (1, 2, 3))
    out = []
    for t in best_tiles:
        for w in warps:
            if impl == QL and w == 8 and t["block_m"] * t["block_n"] < 1024:
                continue    # 8 warps on a tile under 1024 outputs leaves most of them idle
            for s in stages:
                out.append(dict(t, num_warps=w, num_stages=s))
    return dedupe(c for c in out if fits(impl, c, smem_limit))


def phase3(impl, best, M, K, N, sms):
    """split_k for the best config so far, where it can help."""
    if M > 64:
        return []      # at large M the plain grid already has enough programs to fill the GPU
    k_tiles = K // best["block_k"]
    programs = -(-M // best["block_m"]) * -(-N // best["block_n"])
    out = []
    for sk in (2, 4, 8):
        # Each slice needs at least 2 k-tiles, or it is mostly launch and atomic-add overhead. And if
        # the plain grid already gives every SM several programs, more programs will not help.
        if k_tiles >= 2 * sk and programs < 4 * sms:
            out.append(dict(best, split_k=sk))
    return out


def dedupe(configs):
    seen, out = set(), []
    for c in configs:
        key = tuple(c[k] for k in KEYS)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def call_kwargs(impl, c):
    """The keyword arguments the impl takes. gemv has no unpack_once: it always loads each int32 once."""
    return {k: c[k] for k in KEYS if not (impl == GV and k == "unpack_once")}


def params_str(c):
    return (f"bm{c['block_m']} bn{c['block_n']} bk{c['block_k']} w{c['num_warps']} s{c['num_stages']}"
            f" u{int(c['unpack_once'])} sk{c['split_k']}")


def spec_class(v):
    # Triton compiles a separate copy of a kernel when an integer argument is 1 or a multiple of 16,
    # so the same config can compile up to 3 times across different M. Used only for the estimate.
    return 1 if v == 1 else (16 if v % 16 == 0 else 0)


def plan(shapes, ms, impls, smem_limit, sms, top_k):
    """Planned work: exact phase-1 configs, and upper bounds for phases 2 and 3 (they depend on results)."""
    pairs, timed, compiles = [], 0, set()
    for K, N in shapes:
        for M in ms:
            entry = {"K": K, "N": N, "M": M, "impls": {}}
            for impl in impls:
                if impl == GV and M > 16:
                    continue
                p1 = phase1(impl, M, smem_limit)
                # Upper bound for phase 2: top_k tiles x every (warps, stages) pair except the one phase 1
                # already measured; phase 3: 3 split-K values.
                p2 = top_k * ((2 * 4 if impl == QL else 3 * 3) - 1)
                p3 = 3 if M <= 64 else 0
                entry["impls"][impl] = (p1, p2, p3)
                timed += len(p1) + p2 + p3 + (1 if impl == QL else 0)
                for c in p1:
                    compiles.add((impl, tuple(c[k] for k in KEYS), spec_class(M)))
                # Assume every phase-2 and phase-3 config is a new compile: an upper bound.
                compiles.update((impl, "p23", K, N, M, i) for i in range(p2 + p3))
            pairs.append(entry)
    return pairs, timed, len(compiles)


def estimate_seconds(timed, compiles, warmup_ms, rep_ms):
    return timed * ((warmup_ms + rep_ms) / 1e3 + OVERHEAD_S) + compiles * COMPILE_S


# ---------------------------------------------------------------------------------------------------
# Measuring
# ---------------------------------------------------------------------------------------------------

def classify_error(e):
    """'oom' for running out of shared memory or registers, 'error' for anything else."""
    name = type(e).__name__
    if name == "OutOfResources" or "out of resource" in str(e).lower():
        return "oom"
    return "error"


def is_fatal(e):
    # A bad memory access poisons the CUDA context: every later call would fail too, so stop.
    msg = str(e)
    return "illegal memory access" in msg or "CUDA error: an illegal" in msg or "unspecified launch failure" in msg


def check(y, ref):
    """The contract's bar: max |y - ref| <= 1% of max |ref|, with ref in fp32."""
    err = (y.float() - ref).abs().max().item()
    bar = 1e-2 * ref.abs().max().item()
    return err <= bar, err / max(bar / 1e-2, 1e-30)


class Sweep:
    def __init__(self, args, device, timer, csv_writer, csv_file, deadline):
        self.args, self.device, self.timer = args, device, timer
        self.writer, self.csv_file, self.deadline = csv_writer, csv_file, deadline
        self.out_of_time = False

    def write(self, row):
        self.writer.writerow(row)
        self.csv_file.flush()        # flush every row, so a crash or Ctrl-C keeps what was measured

    def run(self, impl, c, case, phase):
        """Compile, check and time one config. Returns the CSV row."""
        K, N, M = case["K"], case["N"], case["M"]
        row = dict(K=K, N=N, M=M, impl=impl, phase=phase, params=params_str(c), **{k: c[k] for k in KEYS},
                   smem_est=estimate_smem_bytes(c["block_m"], c["block_n"], c["block_k"], c["num_stages"],
                                                c["unpack_once"]) if impl == QL else "",
                   us="", gbps="", speedup_vs_fp16="", rel_err="", status="", note="")
        if time.time() > self.deadline:
            self.out_of_time = True
            return None
        fn_impl = IMPLS[impl]
        x, qw, s, z = case["x"], case["qw"], case["s"], case["z"]
        kw = call_kwargs(impl, c)
        fn = lambda: fn_impl(x, qw, s, z, G, **kw)  # noqa: E731
        try:
            check_config(impl, kw, G)
            y = fn()                  # the first call compiles; an out-of-resources error shows up here
            if self.device == "cuda":
                torch.cuda.synchronize()
            ok, rel = check(y, case["ref"])
            row["rel_err"] = f"{rel:.2e}"
            if not ok:
                row["status"] = "wrong"   # a fast wrong answer must never win
                self.write(row)
                return row
            sec = self.timer(fn)
        except Exception as e:  # noqa: BLE001
            if is_fatal(e):
                raise
            row["status"] = classify_error(e)
            row["note"] = f"{type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"
            self.write(row)
            return row
        row["us"] = round(sec * 1e6, 2)
        row["gbps"] = round(case["w4_bytes"] / sec / 1e9, 1)
        row["speedup_vs_fp16"] = round(case["fp16_s"] / sec, 3)
        row["status"] = "ok"
        self.write(row)
        return row

    def search(self, impl, case, p1=None, top_k=2, do_p2=True, do_p3=True):
        """Phases 1 to 3 for one impl on one (shape, M). Returns every row measured."""
        smem, sms = self.args.smem_bytes, self.args.sms
        rows = []
        for c in (p1 if p1 is not None else phase1(impl, case["M"], smem)):
            r = self.run(impl, c, case, "tiles")
            if r is None:
                return rows
            rows.append(r)

        def ranked():
            good = [r for r in rows if r["status"] == "ok"]
            return sorted(good, key=lambda r: r["us"])

        if do_p2 and ranked():
            tiles, seen = [], set()
            for r in ranked():
                key = (r["block_m"], r["block_n"], r["block_k"], r["unpack_once"])
                if key not in seen:
                    seen.add(key)
                    tiles.append({k: r[k] for k in KEYS})
                if len(tiles) == top_k:
                    break
            done = {tuple(r[k] for k in KEYS) for r in rows}
            for c in phase2(impl, tiles, smem):
                if tuple(c[k] for k in KEYS) in done:
                    continue
                r = self.run(impl, c, case, "pipeline")
                if r is None:
                    return rows
                rows.append(r)

        if do_p3 and ranked():
            best = {k: ranked()[0][k] for k in KEYS}
            for c in phase3(impl, best, case["M"], case["K"], case["N"], sms):
                r = self.run(impl, c, case, "split_k")
                if r is None:
                    return rows
                rows.append(r)
        return rows


def make_case(K, N, M, dtype, device, timer):
    """Inputs, the fp32 reference, and the cuBLAS baseline time for one (shape, M)."""
    from minserve.quant import dequantize_weight, quantize_weight

    torch.manual_seed(0)
    w = torch.randn(N, K, device=device, dtype=dtype) * 0.02
    qw, s, z = quantize_weight(w, G)
    x = torch.randn(M, K, device=device, dtype=dtype)
    ref = x.float() @ dequantize_weight(qw, s, z, G)
    fp16_s = timer(lambda: F.linear(x, w))
    act = 2 * M * K + 2 * M * N
    # Minimum bytes over HBM: 4-bit weights, a 2-byte scale and a 1-byte zero per group, activations.
    w4_bytes = K * N // 2 + 3 * (K // G) * N + act
    return dict(K=K, N=N, M=M, x=x, qw=qw, s=s, z=z, ref=ref, fp16_s=fp16_s, w4_bytes=w4_bytes,
                fp16_bytes=2 * K * N + act)


def pick_winner(rows, case, impls_rows_ok):
    """Fastest config that passes a fresh correctness check, and the fastest one without split-K.

    Every config was already checked once, but the winner goes into a table other code will trust,
    so it is checked again on a new call before it is recorded.
    """
    def verified(r):
        kw = call_kwargs(r["impl"], r)
        y = IMPLS[r["impl"]](case["x"], case["qw"], case["s"], case["z"], G, **kw)
        return check(y, case["ref"])[0]

    best = safe = None
    for r in sorted(impls_rows_ok, key=lambda r: r["us"]):
        if best is not None and safe is not None:
            break
        if (best is None or (safe is None and r["split_k"] == 1)) and verified(r):
            if best is None:
                best = r
            if safe is None and r["split_k"] == 1:
                safe = r
    return best, safe


def entry_of(r, case):
    return {"impl": r["impl"], "kwargs": call_kwargs(r["impl"], r), "us": r["us"],
            "fp16_us": round(case["fp16_s"] * 1e6, 2), "speedup_vs_fp16": r["speedup_vs_fp16"]}


def summary_table(tuned, shapes, ms):
    lines = ["best speedup over fp16 cuBLAS per (shape, M); g = gemv path, * = uses split-K",
             "K,N".ljust(12) + "".join(f"{('M=' + str(m)):>10}" for m in ms)]
    for K, N in shapes:
        cells = []
        for m in ms:
            e = tuned.get(f"{K},{N}", {}).get(str(m))
            if e is None:
                cells.append(f"{'-':>10}")
            else:
                tag = ("g" if e["impl"] == GV else "") + ("*" if e["kwargs"]["split_k"] > 1 else "")
                cells.append(f"{e['speedup_vs_fp16']:>8.2f}{tag:<2}")
        lines.append(f"{K},{N}".ljust(12) + "".join(cells))
    return "\n".join(lines)


def parse_shapes(text):
    # "1536x1536,2048x8192" -> [(1536, 1536), (2048, 8192)], each pair being K x N
    return [tuple(int(v) for v in item.lower().split("x")) for item in text.split(",") if item]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shapes", default=None, help="KxN list, e.g. 1536x1536,2048x8192 (default: contract shapes)")
    ap.add_argument("--ms", default=None, help="comma-separated M values (default: 1,2,4,...,2048)")
    ap.add_argument("--quick", action="store_true", help="2 shapes, M in {1,16,256}, top 1 tile")
    ap.add_argument("--max-minutes", type=float, default=40.0, help="stop starting new configs after this")
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    ap.add_argument("--top-k", type=int, default=2, help="tile shapes carried from phase 1 to phase 2")
    ap.add_argument("--warmup", type=int, default=10, help="do_bench warmup, ms")
    ap.add_argument("--rep", type=int, default=40, help="do_bench timed repetitions, ms")
    ap.add_argument("--smem-bytes", type=int, default=None, help="shared memory limit per block (default: ask the GPU)")
    ap.add_argument("--sms", type=int, default=None, help="number of SMs (default: ask the GPU)")
    ap.add_argument("--no-gemv", action="store_true", help="skip the quant_linear_gemv path")
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("--merge", action="store_true", help="update an existing tuned.json instead of replacing it")
    ap.add_argument("--dry-run", action="store_true", help="print the planned configs and estimate; no GPU needed")
    ap.add_argument("--cpu-smoke", action="store_true", help="2 tiny configs in the Triton interpreter")
    args = ap.parse_args()

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    if args.cpu_smoke:
        return cpu_smoke(args)

    shapes = parse_shapes(args.shapes) if args.shapes else (SHAPES[:2] if args.quick else SHAPES)
    ms = [int(m) for m in args.ms.split(",")] if args.ms else ([1, 16, 256] if args.quick else MS)
    if args.quick:
        args.top_k = 1
    for K, N in shapes:
        assert K % G == 0 and N % 8 == 0, f"shape {K}x{N}: K must divide by {G} and N by 8"

    has_gpu = torch.cuda.is_available() and not args.dry_run
    if has_gpu:
        props = torch.cuda.get_device_properties(0)
        args.sms = args.sms or props.multi_processor_count
        args.smem_bytes = args.smem_bytes or getattr(props, "shared_memory_per_block_optin", SMEM_LIMIT_BYTES)
    args.sms = args.sms or DEFAULT_SMS
    args.smem_bytes = args.smem_bytes or SMEM_LIMIT_BYTES

    impls = [QL] + ([GV] if quant_linear_gemv is not None and not args.no_gemv else [])
    if quant_linear_gemv is None and not args.no_gemv:
        print(f"gemv path not included: {GEMV_IMPORT_ERROR}")
    pairs, timed, compiles = plan(shapes, ms, impls, args.smem_bytes, args.sms, args.top_k)
    est = estimate_seconds(timed, compiles, args.warmup, args.rep)
    print(f"plan: {len(pairs)} (shape, M) pairs, impls {impls}, at most {timed} timed configs "
          f"(incl. one fp16 baseline per pair), at most {compiles} compiles")
    print(f"estimate: about {est / 60:.0f} min at {COMPILE_S:.1f} s per compile and "
          f"{(args.warmup + args.rep) / 1e3 + OVERHEAD_S:.2f} s per timing "
          f"(an upper bound: phases 2 and 3 often reuse configs); budget {args.max_minutes:.0f} min")
    if est > args.max_minutes * 60:
        print("  over budget: the sweep will stop starting new configs at the budget and keep what it has")

    if args.dry_run:
        for p in pairs:
            for impl, (p1, p2, p3) in p["impls"].items():
                print(f"\n[{p['K']},{p['N']} M={p['M']}] {impl}: phase 1 has {len(p1)} configs, "
                      f"then at most {p2} in phase 2 and {p3} in phase 3")
                for c in p1:
                    print(f"  {params_str(c)}")
        return 0

    assert torch.cuda.is_available(), "the sweep needs a GPU (or use --dry-run / --cpu-smoke)"
    timer = lambda fn: triton.testing.do_bench(fn, warmup=args.warmup, rep=args.rep, return_mode="median") / 1e3  # noqa: E731
    gpu = torch.cuda.get_device_name().replace(" ", "_")
    meta = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                cuda=torch.version.cuda, capability=f"sm_{props.major}{props.minor}", sms=args.sms,
                smem_bytes=args.smem_bytes, dtype=args.dtype, warmup_ms=args.warmup, rep_ms=args.rep,
                impls=impls, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    return run_sweep(args, shapes, ms, impls, pairs, dtype, "cuda", timer, gpu, meta)


def run_sweep(args, shapes, ms, impls, pairs, dtype, device, timer, gpu, meta, p1_override=None):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = out_dir / f"{gpu}_sweep.csv", out_dir / f"{gpu}_tuned.json"
    tuned = {}
    if args.merge and json_path.exists():
        tuned = json.loads(json_path.read_text())
    start = time.time()
    budget = args.max_minutes * 60
    fields = ["K", "N", "M", "impl", "phase", "params", *KEYS, "smem_est", "us", "gbps",
              "speedup_vs_fp16", "rel_err", "status", "note"]
    skipped = []
    mode = "a" if args.merge and csv_path.exists() else "w"
    with csv_path.open(mode, newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        if mode == "w":
            wr.writeheader()
        sweep = Sweep(args, device, timer, wr, f, start + budget)
        for i, p in enumerate(pairs):
            K, N, M = p["K"], p["N"], p["M"]
            if sweep.out_of_time or time.time() >= start + budget:
                sweep.out_of_time = True
                skipped.append(f"{K},{N},M={M}")
                continue
            case = make_case(K, N, M, dtype, device, timer)
            base = dict(K=K, N=N, M=M, impl=f"{args.dtype}_cublas", phase="baseline", params="",
                        us=round(case["fp16_s"] * 1e6, 2),
                        gbps=round(case["fp16_bytes"] / case["fp16_s"] / 1e9, 1),
                        speedup_vs_fp16=1.0, status="ok")
            wr.writerow(base)
            # Behind schedule? Then carry only the single best tile into phase 2, so every remaining
            # (shape, M) still gets at least its phase-1 search before the budget runs out.
            behind = time.time() - start > 0.9 * budget * (i + 1) / len(pairs)
            top_k = 1 if behind else args.top_k
            rows = []
            for impl in p["impls"]:
                if p1_override is not None:
                    rows += sweep.search(impl, case, p1=p1_override[impl], do_p2=False, do_p3=False)
                else:
                    rows += sweep.search(impl, case, top_k=top_k)
            ok = [r for r in rows if r["status"] == "ok"]
            best, safe = pick_winner(rows, case, ok)
            if best is None:
                print(f"[{K},{N} M={M}] no correct config measured")
                continue
            e = entry_of(best, case)
            if safe is not None and safe is not best:
                e["contract_safe"] = entry_of(safe, case)   # best without the split-K scratch buffer
            tuned.setdefault(f"{K},{N}", {})[str(M)] = e
            print(f"[{K},{N} M={M}] fp16 {case['fp16_s'] * 1e6:.1f} us, best {best['impl']} "
                  f"{best['params']} {best['us']} us ({best['speedup_vs_fp16']}x); {len(rows)} configs, "
                  f"{sum(r['status'] in ('oom', 'error') for r in rows)} failed, "
                  f"{(time.time() - start) / 60:.1f} min elapsed", flush=True)
            tuned["_meta"] = dict(meta, finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                                  minutes=round((time.time() - start) / 60, 1), skipped=skipped)
            json_path.write_text(json.dumps(tuned, indent=2))   # after every pair, so nothing is lost

    tuned["_meta"] = dict(meta, finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                          minutes=round((time.time() - start) / 60, 1), skipped=skipped)
    json_path.write_text(json.dumps(tuned, indent=2))
    if skipped:
        print(f"budget reached: {len(skipped)} (shape, M) pairs not measured: {', '.join(skipped)}")
    print(summary_table(tuned, shapes, ms))
    print(f"wrote {csv_path} and {json_path}")
    return 0


def cpu_smoke(args):
    """Run the real code paths on a tiny case in Triton's interpreter, to catch bugs without a GPU.

    The timings mean nothing (the interpreter runs NumPy, one program at a time), so time.perf_counter
    on a single call stands in for do_bench, which needs a GPU.
    """
    assert os.environ.get("TRITON_INTERPRET") == "1"
    K, N, M = 256, 64, 3

    def timer(fn):
        t = time.perf_counter()
        fn()
        return time.perf_counter() - t

    p1 = {QL: [cfg(), cfg(block_n=32, block_k=32, unpack_once=True, split_k=2)]}
    impls = [QL]
    if quant_linear_gemv is not None and not args.no_gemv:
        p1[GV] = [cfg(block_m=4, block_n=32, block_k=32)]
        impls.append(GV)
    pairs = [{"K": K, "N": N, "M": M, "impls": {impl: None for impl in impls}}]
    args.max_minutes, args.merge = 5.0, False
    args.smem_bytes, args.sms = args.smem_bytes or SMEM_LIMIT_BYTES, args.sms or DEFAULT_SMS
    meta = dict(gpu="cpu (Triton interpreter)", smoke=True, torch=torch.__version__, triton=triton.__version__)
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    return run_sweep(args, [(K, N)], [M], impls, pairs, dtype, "cpu", timer, "cpu_interpreter", meta, p1)


if __name__ == "__main__":
    sys.exit(main())
