# triton-kernel: 4-bit weight-only matmul (W4A16) for minserve

`y = x @ dequant(W) + bias`, with W stored as 4-bit integers plus a scale and zero point per group of
128 input channels. The weights are dequantized in registers, so GPU memory only ever moves about 4.19 bits
per weight instead of 16. That is what makes decode (small M, memory-bound) faster.

Format and function signature: `KERNEL_INTERFACE.md` (v1) in the minserve engine. The engine's
`minserve/quant.py` is the source of truth; the tests import it from there, so clone minserve next to
this folder as `serving-engine/`, or point `MINSERVE_PATH` at it.

## Reading order

1. `triton_kernel/tiled_reference.py`: the algorithm as plain PyTorch loops, one tile at a time.
2. `triton_kernel/kernel.py`: the same loop as a Triton kernel, one program per output tile.
3. `tests/`: what "correct" means (the contract's error bar, ragged shapes, the sign-bit trap).
   `test_crosscheck.py` checks every variant against two references that share no code: the
   engine's and `independent_reference.py`, written from the spec in float64.
4. `bench/bench.py`: how GPU code is timed honestly.

## Run

```bash
python -m pytest -q tests          # CPU: uses Triton's interpreter, about 3 minutes
bash bench/run_on_gpu.sh           # any NVIDIA GPU on Linux or WSL2; see docs/LOCAL_GPU.md
```

On CPU the largest shapes and all bf16 cases are skipped (the interpreter is slow and has no bf16);
they run on the GPU.

## Status

- [x] M1 tiled reference, tested against the engine's reference
- [x] M2 Triton kernel v1, correct in the interpreter on every contract shape that fits the CPU budget
- [ ] M3 GPU correctness and benchmark (scripts ready, not yet run)
- [x] M4a `unpack_once=True`: load each int32 once (off by default until measured)
- [x] M4b `split_k=N`: split K across programs for small M (off by default; needs an fp32 scratch buffer, which contract v1 does not allow)
- [ ] M4c autotune block sizes per M (needs a GPU to mean anything)
- [ ] M5 inside the engine: decode tokens/s and perplexity, fp16 vs int4

Versions used: torch 2.15.0, triton 3.9.0.
