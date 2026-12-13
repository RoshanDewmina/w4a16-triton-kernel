"""Milestone 4c: config picking (triton_kernel/configs.py) and the sweep script (bench/sweep.py), on CPU.

What a CPU can check: that every config we might hand the kernel is one it accepts, that table lookups
round and fall back the way the docstrings say, that quant_linear_auto gives the right answer, and that
the sweep's code paths run. What it cannot check: which config is fastest. That needs the GPU sweep.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from conftest import ROOT, assert_matches_ref, make_case
from minserve.quant import quant_linear_ref
from triton_kernel import quant_linear
from triton_kernel.configs import (
    BUCKETS, SMEM_BUDGET_BYTES, bucket_for, check_config, estimate_smem_bytes, get_impl, heuristic_config,
    pick_config, quant_linear_auto,
)

CONTRACT_SHAPES = [(1536, 1536), (1536, 256), (1536, 8960), (8960, 1536), (2048, 8192)]
SWEEP = ROOT / "bench" / "sweep.py"


def load_sweep():
    # Import bench/sweep.py as a module (it is a script, not part of a package).
    spec = importlib.util.spec_from_file_location("sweep_under_test", SWEEP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_table():
    # Two measured shapes, a few buckets each. The 1536,256 entry at M = 4 uses split-K and carries
    # a contract-safe alternative, the way sweep.py writes it.
    ql = lambda **kw: {"block_m": 16, "block_n": 64, "block_k": 64, "num_warps": 4, "num_stages": 2,  # noqa: E731
                       "unpack_once": False, "split_k": 1, **kw}
    e = lambda kw, impl="quant_linear": {"impl": impl, "kwargs": kw, "us": 1.0, "fp16_us": 2.0,  # noqa: E731
                                         "speedup_vs_fp16": 2.0}
    return {
        "_meta": {"gpu": "fake"},
        "1536,256": {
            "1": e(ql(block_n=32)),
            "4": {**e(ql(block_n=32, split_k=4)), "contract_safe": e(ql(block_n=32, unpack_once=True))},
            "64": e(ql(block_m=64, block_n=128)),
        },
        "2048,8192": {
            "1": e(ql(block_n=256, unpack_once=True)),
            "256": e(ql(block_m=128, block_n=128, num_warps=8, num_stages=3, unpack_once=True)),
        },
    }


# --- every config we can return is one the kernel accepts ------------------------------------------

def every_heuristic_config():
    seen = {}
    for K, N in CONTRACT_SHAPES:
        for M in list(range(1, 300)) + [511, 512, 513, 2047, 2048, 4096, 10000]:
            impl, kw = heuristic_config(M, K, N)
            seen[(impl, tuple(sorted(kw.items())))] = (impl, kw)
    return list(seen.values())


def test_heuristic_never_uses_split_k_and_fits_shared_memory():
    for impl, kw in every_heuristic_config():
        assert impl == "quant_linear"
        assert kw["split_k"] == 1, "split-K needs an fp32 scratch buffer that contract v1 forbids"
        est = estimate_smem_bytes(kw["block_m"], kw["block_n"], kw["block_k"], kw["num_stages"], kw["unpack_once"])
        assert est < SMEM_BUDGET_BYTES, (kw, est)


def test_smem_estimate_reproduces_the_measured_failure():
    # On the RTX 5070, (BM16, BN128, BK128, 2 stages) failed asking for exactly 102400 bytes.
    assert estimate_smem_bytes(16, 128, 128, 2) == 102400
    assert estimate_smem_bytes(16, 64, 64, 2) < SMEM_BUDGET_BYTES      # the default fits


@pytest.mark.parametrize("impl_kw", every_heuristic_config(), ids=lambda c: str(sorted(c[1].items())))
def test_heuristic_configs_pass_the_kernel_asserts(impl_kw):
    # Run each distinct config through the real kernel once, so kernel.py's own asserts judge it.
    impl, kw = impl_kw
    check_config(impl, kw)
    x, qw, s, z, b = make_case(1, 128, 16, bias=True)
    assert_matches_ref(get_impl(impl)(x, qw, s, z, 128, b, **kw), x, qw, s, z, b)


def test_every_config_the_sweep_can_produce_is_valid():
    # A tuned table can only hold configs the sweep timed, so checking the sweep's whole search space
    # covers every config pick_config can return from a table.
    sw = load_sweep()
    impls = [sw.QL] + ([sw.GV] if sw.quant_linear_gemv is not None else [])
    for M in sw.MS:
        for impl in impls:
            if impl == sw.GV and M > 16:
                continue
            p1 = sw.phase1(impl, M, sw.SMEM_LIMIT_BYTES)
            assert p1, (impl, M)
            p2 = sw.phase2(impl, p1, sw.SMEM_LIMIT_BYTES)
            for c in p1 + p2:
                for K, N in CONTRACT_SHAPES:
                    for c3 in [c] + sw.phase3(impl, c, M, K, N, sw.DEFAULT_SMS):
                        kw = sw.call_kwargs(impl, c3)
                        check_config(impl, kw)
                        if impl == sw.QL:
                            assert c3["block_m"] <= max(16, 2 * sw.next_pow2(M))
                            assert M <= 64 or c3["split_k"] == 1
                            assert (K // c3["block_k"]) >= 2 * c3["split_k"] or c3["split_k"] == 1


def test_check_config_rejects_what_the_kernel_rejects():
    for bad in ({"block_m": 8}, {"block_n": 48}, {"block_k": 256}, {"split_k": 0}, {"bogus": 1}):
        with pytest.raises(ValueError):
            check_config("quant_linear", bad)
    with pytest.raises(ValueError):
        check_config("quant_linear_gemv", {"unpack_once": True})   # gemv has no such option
    with pytest.raises(ValueError):
        check_config("nope", {})


# --- buckets and table lookup ------------------------------------------------------------------------

def test_bucket_rounds_up():
    assert [bucket_for(m) for m in (1, 2, 3, 5, 16, 17, 65, 300, 513, 2048, 5000)] == \
           [1, 2, 4, 8, 16, 32, 128, 512, 2048, 2048, 2048]
    assert bucket_for(3, [1, 64]) == 64 and bucket_for(100, [1, 64]) == 64
    assert list(BUCKETS) == sorted(BUCKETS)


def test_table_lookup_rounds_m_up_and_matches_shape():
    t = fake_table()
    assert pick_config(1, 1536, 256, t)[1]["block_n"] == 32
    assert pick_config(2, 1536, 256, t, allow_split_k=True)[1]["split_k"] == 4        # M = 2 rounds up to the M = 4 entry
    assert pick_config(5, 1536, 256, t)[1]["block_m"] == 64       # 5 -> next measured bucket, 64
    assert pick_config(4000, 1536, 256, t)[1]["block_m"] == 64    # past the largest: use the largest
    assert pick_config(200, 2048, 8192, t)[1]["block_m"] == 128


def test_table_falls_back_to_closest_shape():
    t = fake_table()
    # 1536 x 8960 is closer in size to 2048 x 8192 than to 1536 x 256.
    assert pick_config(1, 1536, 8960, t)[1]["block_n"] == 256
    # 1536 x 512 is closest to 1536 x 256.
    assert pick_config(1, 1536, 512, t)[1]["block_n"] == 32


def test_allow_split_k_false_uses_the_contract_safe_entry():
    t = fake_table()
    impl, kw = pick_config(4, 1536, 256, t, allow_split_k=False)
    assert kw["split_k"] == 1 and kw["unpack_once"] is True


def test_bad_or_empty_table_falls_back_to_heuristic():
    bad = {"1536,256": {"1": {"impl": "quant_linear", "kwargs": {"block_m": 8}}}}
    assert pick_config(1, 1536, 256, bad) == heuristic_config(1, 1536, 256)
    unknown = {"1536,256": {"1": {"impl": "someday_kernel", "kwargs": {}}}}
    assert pick_config(1, 1536, 256, unknown) == heuristic_config(1, 1536, 256)
    assert pick_config(1, 1536, 256, {"_meta": {}}) == heuristic_config(1, 1536, 256)


def test_env_var_names_the_table(tmp_path, monkeypatch):
    path = tmp_path / "tuned.json"
    path.write_text(json.dumps(fake_table()))
    monkeypatch.setenv("W4A16_TUNED", str(path))
    assert pick_config(1, 1536, 256)[1]["block_n"] == 32
    monkeypatch.delenv("W4A16_TUNED")
    assert pick_config(1, 1536, 256) == heuristic_config(1, 1536, 256)
    monkeypatch.setenv("W4A16_TUNED", str(tmp_path / "missing.json"))
    with pytest.raises(FileNotFoundError):
        pick_config(1, 1536, 256)


# --- quant_linear_auto gives the right answer --------------------------------------------------------

@pytest.mark.parametrize("M,K,N", [(3, 256, 64), (80, 128, 40)])
def test_auto_matches_reference(M, K, N):
    # M = 3 takes the decode defaults; M = 80 takes the large-M tiles (BM64 BN128, ragged N).
    x, qw, s, z, b = make_case(M, K, N, bias=True)
    assert_matches_ref(quant_linear_auto(x, qw, s, z, 128, b), x, qw, s, z, b)


def test_auto_with_table_matches_reference():
    x, qw, s, z, b = make_case(4, 256, 64, bias=True)    # not in the table: falls back to 1536,256
    t = fake_table()
    for allow in (True, False):
        y = quant_linear_auto(x, qw, s, z, 128, b, table=t, allow_split_k=allow)
        assert_matches_ref(y, x, qw, s, z, b)


@pytest.mark.skipif(get_impl("quant_linear_gemv") is None, reason="gemv.py not importable")
def test_auto_dispatches_to_gemv():
    t = {"256,64": {"4": {"impl": "quant_linear_gemv", "kwargs": {
        "block_m": 4, "block_n": 32, "block_k": 32, "num_warps": 4, "num_stages": 2, "split_k": 1}}}}
    assert pick_config(3, 256, 64, t)[0] == "quant_linear_gemv"
    x, qw, s, z, b = make_case(3, 256, 64, bias=True)
    assert_matches_ref(quant_linear_auto(x, qw, s, z, 128, b, table=t), x, qw, s, z, b)


# --- the sweep script ---------------------------------------------------------------------------------

def run_script(*args, timeout=180):
    env = dict(os.environ)
    env.pop("TRITON_INTERPRET", None)        # the script must set it itself for --cpu-smoke
    return subprocess.run([sys.executable, str(SWEEP), *args], capture_output=True, text=True,
                          timeout=timeout, env=env, cwd=str(ROOT))


def test_sweep_dry_run():
    r = run_script("--dry-run", "--quick")
    assert r.returncode == 0, r.stderr
    assert "plan:" in r.stdout and "estimate:" in r.stdout and "bm16 bn64 bk64 w4 s2 u0 sk1" in r.stdout


def test_sweep_cpu_smoke(tmp_path):
    r = run_script("--cpu-smoke", "--out-dir", str(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    tuned = json.loads((tmp_path / "cpu_interpreter_tuned.json").read_text())
    entry = tuned["256,64"]["3"]
    check_config(entry["impl"], entry["kwargs"])
    rows = (tmp_path / "cpu_interpreter_sweep.csv").read_text().splitlines()
    assert len(rows) >= 4 and all(",ok," in row for row in rows[1:]), rows   # header, baseline, 2 configs


def test_sweep_search_phases_with_a_fake_kernel(tmp_path):
    # Drive the whole search (phases 1 to 3, winner check, JSON) with a fake kernel and a fake clock,
    # so the selection logic is tested without a GPU. The fake makes split_k = 4 and 3 stages fastest.
    import argparse

    sw = load_sweep()
    last = {}

    def fake_kernel(x, qw, s, z, g, bias=None, **kw):
        last["kw"] = kw
        return quant_linear_ref(x, qw, s, z, g, bias)

    def fake_timer(fn):
        last.clear()
        fn()
        kw = last.get("kw")
        if kw is None:
            return 100e-6                            # the fp16 baseline
        return (50 - 10 * (kw["split_k"] == 4) - 5 * (kw["num_stages"] == 3) - kw["block_n"] / 64) * 1e-6

    sw.IMPLS[sw.QL] = fake_kernel
    args = argparse.Namespace(out_dir=str(tmp_path), merge=False, max_minutes=5.0, top_k=2, dtype="fp16",
                              smem_bytes=sw.SMEM_LIMIT_BYTES, sms=sw.DEFAULT_SMS)
    pairs, _, _ = sw.plan([(1024, 256)], [1, 128], [sw.QL], args.smem_bytes, args.sms, args.top_k)
    sw.run_sweep(args, [(1024, 256)], [1, 128], [sw.QL], pairs, torch.float16, "cpu", fake_timer, "fake",
                 {"gpu": "fake"})
    tuned = json.loads((tmp_path / "fake_tuned.json").read_text())
    m1 = tuned["1024,256"]["1"]
    assert m1["kwargs"]["split_k"] == 4 and m1["kwargs"]["num_stages"] == 3
    assert m1["contract_safe"]["kwargs"]["split_k"] == 1
    assert tuned["1024,256"]["128"]["kwargs"]["split_k"] == 1      # no split-K above M = 64
    assert m1["speedup_vs_fp16"] > 1
    # And the table it wrote is one pick_config can use.
    assert pick_config(1, 1024, 256, tuned, allow_split_k=True) == ("quant_linear", m1["kwargs"])
    assert pick_config(1, 1024, 256, tuned, allow_split_k=False)[1]["split_k"] == 1


def test_sweep_stops_at_the_budget(tmp_path):
    import argparse

    sw = load_sweep()
    args = argparse.Namespace(out_dir=str(tmp_path), merge=False, max_minutes=0.0, top_k=2, dtype="fp16",
                              smem_bytes=sw.SMEM_LIMIT_BYTES, sms=sw.DEFAULT_SMS)
    pairs, _, _ = sw.plan([(1024, 256)], [1], [sw.QL], args.smem_bytes, args.sms, args.top_k)
    sw.run_sweep(args, [(1024, 256)], [1], [sw.QL], pairs, torch.float16, "cpu", lambda fn: 1.0, "budget",
                 {"gpu": "fake"})
    tuned = json.loads((tmp_path / "budget_tuned.json").read_text())
    assert tuned["_meta"]["skipped"] == ["1024,256,M=1"]
