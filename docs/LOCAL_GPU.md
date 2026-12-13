# Running on your own NVIDIA GPU (RTX 5070 or similar)

Triton runs on Linux. On a Windows PC use WSL2 (Linux inside Windows), which can use the GPU through
the normal Windows NVIDIA driver. On a Linux PC, skip to step 4.

What the RTX 5070 brings: Blackwell (GB205, compute capability sm_120), 48 SMs, 12 GB GDDR7,
672 GB/s memory bandwidth, 48 MB L2. The largest test or benchmark tensors here are under 100 MB,
so 12 GB is far more than enough.

## Windows: one-time setup

1. Update the NVIDIA driver in Windows (GeForce or Studio driver) to version **580 or newer**. This
   is needed for the CUDA 13 build of PyTorch. Do **not** install an NVIDIA driver inside WSL; WSL
   uses the Windows one.
2. In PowerShell as administrator: `wsl --install -d Ubuntu-24.04`, then restart and create a Linux
   user when Ubuntu opens.
3. In the Ubuntu window, check the GPU is visible: `nvidia-smi` should list the RTX 5070.

## Every machine (Linux or WSL2)

4. Tools: `sudo apt update && sudo apt install -y python3-venv git gh`
5. Sign in to GitHub so the private repos can be cloned: `gh auth login`
6. Clone both repos side by side, inside the Linux home folder (files under `/mnt/c` are much slower):

   ```bash
   mkdir -p ~/code && cd ~/code
   gh repo clone RoshanDewmina/minserve serving-engine
   gh repo clone RoshanDewmina/w4a16-triton-kernel
   cd w4a16-triton-kernel
   ```

7. Close games and other GPU-heavy apps (a GPU that also drives your monitor gives noisier numbers),
   then run everything with one command:

   ```bash
   bash bench/run_on_gpu.sh
   ```

   It checks the driver, makes a private `.venv`, installs pinned PyTorch 2.15 / Triton 3.9 (built
   for sm_120), runs every test on the GPU (including bf16 and the large cases the CPU skipped), then
   benchmarks and writes `results/*.csv`, `*.env.json` and two charts.

8. Send back the `results/` folder (or push it to a branch) and the terminal output if anything fails.

## What to expect

- At M = 1 the kernel should beat fp16 cuBLAS because it moves about 3.8x fewer bytes; the gap
  shrinks as M grows. These are untuned tiles, so treat large-M numbers as a starting point.
- A failing test on the GPU is useful information, not a disaster: paste the output and it gets fixed
  before any number goes on the resume.
