"""Turn a bench CSV into the two charts that tell the story.

1. Speedup over fp16 cuBLAS against M, one line per shape: above 1 at small M, falling as M grows.
2. Achieved memory bandwidth at M = 1 against the GPU's peak: how close the kernel gets to the roofline.

    python bench/plot.py results/NVIDIA_A100-SXM4-80GB.csv --peak-gbps 2039
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--peak-gbps", type=float, required=True, help="the GPU's spec-sheet HBM bandwidth")
args = ap.parse_args()

rows = list(csv.DictReader(open(args.csv)))
t = {(int(r["K"]), int(r["N"]), int(r["M"]), r["impl"]): float(r["us"]) for r in rows}
shapes = sorted({(k, n) for k, n, _, _ in t})

fig, ax = plt.subplots(figsize=(7, 4))
for K, N in shapes:
    ms = sorted({m for k, n, m, i in t if (k, n) == (K, N) and i == "triton_w4"})
    ax.plot(ms, [t[K, N, m, "fp16_cublas"] / t[K, N, m, "triton_w4"] for m in ms], marker="o", label=f"K={K}, N={N}")
ax.axhline(1, color="gray", lw=1, ls="--")
ax.set_xscale("log", base=2)
ax.set_xlabel("M (tokens in the batch)")
ax.set_ylabel("speedup over fp16 cuBLAS")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(Path(args.csv).with_name(Path(args.csv).stem + "_speedup.png"), dpi=150)

bw = defaultdict(dict)
for r in rows:
    if r["M"] == "1" and r["gbps"]:
        bw[r["impl"]][f'{r["K"]}x{r["N"]}'] = float(r["gbps"])
fig, ax = plt.subplots(figsize=(7, 4))
labels = [f"{k}x{n}" for k, n in shapes]
width = 0.8 / max(len(bw), 1)
for i, (impl, vals) in enumerate(sorted(bw.items())):
    ax.bar([j + i * width for j in range(len(labels))], [vals.get(l, 0) for l in labels], width, label=impl)
ax.axhline(args.peak_gbps, color="red", ls="--", lw=1, label="spec peak")
ax.set_xticks([j + 0.4 - width / 2 for j in range(len(labels))], labels)
ax.set_ylabel("achieved GB/s at M = 1")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(Path(args.csv).with_name(Path(args.csv).stem + "_bandwidth.png"), dpi=150)
print("saved charts next to", args.csv)
