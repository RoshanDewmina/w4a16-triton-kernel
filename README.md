# w4a16-triton-kernel: 4-bit Weight-Only Matmul (W4A16) for `minserve`

`y = x @ dequant(W) + bias`, storing `W` as packed 4-bit integers (`int32`, 8 weights/word) with
per-group (`group_size=128`) fp16 scale and uint8 zero point (~4.19 bits/weight vs 16). Dequantizes
in registers so memory-bound LLM decode moves ~3.8x fewer bytes from VRAM.

Format contract: `KERNEL_INTERFACE.md` (v1) in `minserve`. Cross-checked against two independent
references (`minserve/quant.py` and `tests/independent_reference.py` in float64).

## Status (2026-12-15, RTX 5070)

- [x] M1 tiled reference, tested against `minserve/quant.py`
- [x] M2 Triton W4A16 kernel v1 + cross-check tests
- [x] M3 GPU verification on RTX 5070 (`sm_120`): **539 / 539 tests passed** (0 skipped)
- [x] M4a/b `unpack_once` + `split_k` for small-M SM occupancy
- [x] M4c/d Tile autotune sweep (`bench/sweep.py`) + `gemv.py` decode path + tuned dispatch (`configs.py`)
- [x] M5 Integrated end-to-end inside `minserve` (Qwen2.5-1.5B FP16 vs W4A16 + Qwen2.5-7B on 12 GB)

---

## RTX 5070 Tuned Kernel Results (2026-12-15)

Hardware: NVIDIA GeForce RTX 5070 12 GB (672 GB/s peak, WSL2), PyTorch `2.15.0+cu132`, Triton `3.9.0`.
Full sweep & raw logs on branch `gpu-results-2026-12-15`; summary CSV/charts in `results/`.

| Layer Shape `(K, N)` | `M` | fp16 cuBLAS | Untuned W4A16 | **Tuned W4A16** | Speedup vs fp16 | PyTorch `tinygemm` |
|---|---:|---:|---:|---:|---:|---:|
| `(1536, 8960)` Qwen 1.5B gate/up | 1 | 59.1 us | 42.2 us | **23.9 us** *(split-K)* | **2.47x** (302 GB/s) | 21.9 us |
| `(1536, 8960)` | 16 | 59.3 us | 42.9 us | **30.8 us** | **1.93x** (245 GB/s) | 34.7 us |
| `(1536, 8960)` | 32 | 67.5 us | 61.3 us | **36.7 us** | **1.84x** (215 GB/s) | 61.3 us |
| `(1536, 8960)` | 64 | 61.2 us | 108.4 us | **47.0 us** | **1.30x** (2.39x vs tinygemm) | 112.5 us |
| `(1536, 8960)` prefill | 2048 | 826.2 us | 3,360.6 us | **931.7 us** | **0.89x** (3.6x vs untuned) | 3,384.3 us |
| `(2048, 8192)` Llama-style MLP | 1 | 67.5 us | 49.0 us | **36.8 us** *(split-K)* | **1.84x** (240 GB/s) | 22.4 us |
| `(2048, 8192)` | 16 | 73.6 us | 49.0 us | **38.8 us** *(split-K)* | **1.90x** (235 GB/s) | 40.8 us |
| `(2048, 8192)` | 64 | 77.7 us | 133.0 us | **59.3 us** | **1.31x** (2.31x vs tinygemm) | 137.1 us |
| `(8960, 1536)` down-proj | 1 | 57.2 us | 118.7 us | **30.9 us** *(split-K)* | **1.85x** (234 GB/s) | 21.9 us |
| `(8960, 1536)` | 16 | 79.7 us | 120.7 us | **42.9 us** | **1.86x** (176 GB/s) | 42.9 us |

- **Decode (`M=1..64`):** Autotuning + split-K reaches **up to 2.47x over fp16 cuBLAS** at `M=1` (`23.94 us` vs `59.10 us` on `1536x8960`). At `M=1`, PyTorch CUDA `tinygemm` still wins (`21.89 us`); our tuned Triton kernel overtakes `tinygemm` from `M=16` onward and beats it by **up to 2.39x at `M=64`**.
- **Prefill (`M=2048`):** Recovers to **89–94% of fp16 cuBLAS on MLP/square shapes** (`61 TFLOPS` on `2048x8192`, vs ~25% untuned and ~24% `tinygemm`; small `1536x256` projection reaches `77%`).
- **End-to-end inside `minserve` (RTX 5070, CUDA graphs):** **1.30–1.53x faster decode** (`226.3` vs `148.2 tok/s` at B=1; `4,912.5` vs `3,782.5 tok/s` at B=32) and **2.66x less weights VRAM** (`1.08 GiB` vs `2.88 GiB`) on `Qwen2.5-1.5B-Instruct`; runs **`Qwen2.5-7B-Instruct` in `5.26 GiB` weights (`6.16 GiB` peak at B=32)** (`74.2 tok/s` at B=1, `1,534 tok/s` at B=32) on a 12 GB card where FP16 OOMs.

![Speedup](results/NVIDIA_GeForce_RTX_5070_speedup.png)
![Bandwidth](results/NVIDIA_GeForce_RTX_5070_bandwidth.png)

## Reproduce (Two-Repo Setup)

Tests import the reference quantizer (`minserve/quant.py`) from the sibling `minserve` repo. Clone both side-by-side and set `MINSERVE_PATH`:

```bash
git clone https://github.com/RoshanDewmina/minserve.git
git clone https://github.com/RoshanDewmina/w4a16-triton-kernel.git
cd w4a16-triton-kernel
export MINSERVE_PATH="$(pwd)/../minserve"

REQUIRE_GPU=1 python -m pytest -q -rf -p no:cacheprovider   # 539/539 on RTX 5070
W4A16_TUNED=results/NVIDIA_GeForce_RTX_5070_tuned.json python bench/bench.py
python bench/plot.py --peak-gbps 672 results/NVIDIA_GeForce_RTX_5070.csv
```
