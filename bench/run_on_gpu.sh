#!/usr/bin/env bash
# One command for a rented GPU box: install, test, benchmark, chart.
#   bash bench/run_on_gpu.sh            (from the triton-kernel folder, with serving-engine beside it)
# Peak bandwidth is needed for the chart: A100 80GB SXM 2039, A100 40GB 1555, L4 300, RTX 4090 1008 GB/s.
set -euo pipefail
cd "$(dirname "$0")/.."
PEAK_GBPS="${PEAK_GBPS:?set PEAK_GBPS to the spec-sheet bandwidth in GB per s}"

nvidia-smi
python -m pip install --quiet "torch==2.15.0" "triton~=3.9.0" pytest matplotlib numpy

echo "== correctness on GPU (includes the cases skipped on CPU, and bf16) =="
python -m pytest -q tests

echo "== benchmark =="
python bench/bench.py
CSV=$(ls -t results/*.csv | head -1)
python bench/plot.py "$CSV" --peak-gbps "$PEAK_GBPS"
echo "done: $CSV and charts in results/"
