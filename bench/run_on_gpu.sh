#!/usr/bin/env bash
# One command on any NVIDIA GPU machine running Linux or WSL2: check, install, test, benchmark, chart.
#
#   bash bench/run_on_gpu.sh
#
# Run it from the triton-kernel folder, with the minserve engine cloned next to it as serving-engine/
# (or set MINSERVE_PATH). It makes its own virtual environment in .venv so nothing system-wide changes.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== 1. GPU and driver =="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
DRIVER_MAJOR=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
# The PyPI build of torch 2.15 uses CUDA 13.2. CUDA 13.x needs driver 580 or newer (NVIDIA's
# CUDA release notes, minor version compatibility table).
if [ "$DRIVER_MAJOR" -lt 580 ]; then
  echo "Driver $DRIVER_MAJOR is older than 580, which CUDA 13 needs. Update the NVIDIA driver first."; exit 1
fi

echo "== 2. Python environment =="
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --quiet --upgrade pip
# torch 2.15 from PyPI is built for sm_75 .. sm_120, so it covers RTX 50-series (Blackwell, sm_120).
python -m pip install --quiet "torch==2.15.0" "triton~=3.9.0" pytest numpy matplotlib
python - <<'PY'
import torch
assert torch.cuda.is_available(), "PyTorch cannot see the GPU"
p = torch.cuda.get_device_properties(0)
print(f"{p.name}: sm_{p.major}{p.minor}, {p.multi_processor_count} SMs, {p.total_memory/1e9:.1f} GB")
arch = f"sm_{p.major}{p.minor}"
assert arch in torch.cuda.get_arch_list(), f"this PyTorch build has no kernels for {arch}"
PY

echo "== 3. Correctness on the GPU (includes the cases skipped on CPU, and bf16) =="
REQUIRE_GPU=1 python -m pytest -q tests

echo "== 4. Benchmark =="
python bench/bench.py
CSV=$(ls -t results/*.csv | head -1)

# Spec-sheet memory bandwidth for the chart's roofline line. Override with PEAK_GBPS=...
NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$NAME" in
  *"RTX 5070 Ti"*) DEFAULT_PEAK=896 ;;
  *"RTX 5070"*)    DEFAULT_PEAK=672 ;;
  *"RTX 4090"*)    DEFAULT_PEAK=1008 ;;
  *"A100"*"80GB"*) DEFAULT_PEAK=2039 ;;
  *"A100"*)        DEFAULT_PEAK=1555 ;;
  *"L4"*)          DEFAULT_PEAK=300 ;;
  *)               DEFAULT_PEAK="" ;;
esac
PEAK_GBPS="${PEAK_GBPS:-$DEFAULT_PEAK}"
if [ -z "$PEAK_GBPS" ]; then echo "Unknown GPU $NAME: rerun plot with --peak-gbps from its spec sheet"; exit 0; fi
python bench/plot.py "$CSV" --peak-gbps "$PEAK_GBPS"
echo "done: $CSV and charts in results/"
