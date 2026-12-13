# Next GPU run (RTX 5070, WSL2)

Purpose: find out whether tuning (bench/sweep.py) and the no-tensor-core decode path
(triton_kernel/gemv.py) close the gap to PyTorch's tinygemm int4 kernel. The first run is on
branch `gpu-results-2026-12-13`.

Run from the existing clone in WSL2 (`~/projects/w4a16-triton-kernel`, venv `~/projects/.venv`
with torch 2.15.0+cu132 and triton 3.9.0). Nothing else should be using the GPU, because the
timings are only meaningful on an idle card.

```bash
cd ~/projects/w4a16-triton-kernel
git fetch origin && git checkout main && git pull --ff-only
source ~/projects/.venv/bin/activate
export MINSERVE_PATH=~/projects/minserve        # wherever the minserve clone is

# 1. Tests on the GPU (expect every test to pass, none skipped)
REQUIRE_GPU=1 python -m pytest -q -rf -p no:cacheprovider 2>&1 | tee results/tests_5070.txt

# 2. Tile sweep, about 30 minutes; writes results/NVIDIA_GeForce_RTX_5070_sweep.csv and _tuned.json
python bench/sweep.py --dry-run | tail -5        # shows the plan and time estimate
python bench/sweep.py 2>&1 | tee results/sweep_5070.txt

# 3. Re-time every variant with the tuned table, then redraw the charts
W4A16_TUNED=results/NVIDIA_GeForce_RTX_5070_tuned.json python bench/bench.py
python bench/plot.py --peak-gbps 672

# 4. Results go to a new branch, never to main
git checkout -b gpu-results-2026-12-14
git add results/ && git commit -m "RTX 5070: tests, sweep and tuned benchmark"
git push -u origin gpu-results-2026-12-14
```

If the sweep runs out of time, rerun it with `--merge` to fill in the remaining shapes.
