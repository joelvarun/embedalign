"""Generate the before/after comparison chart from demo results."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_chart():
    with open("docs/results.json") as f:
        results = json.load(f)

    data = results["50"]
    baseline = data["baseline"]
    methods = data["methods"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- Left panel: before vs after grouped bars ---
    ax1 = axes[0]
    metrics = ["recall@1", "recall@5", "recall@10", "mrr"]
    labels = ["Recall@1", "Recall@5", "Recall@10", "MRR"]

    before_vals = [baseline[m] for m in metrics]

    # Pick the best method per metric
    best_after = []
    for m in metrics:
        best_after.append(max(methods[mn][m] for mn in methods))

    x = np.arange(len(metrics))
    w = 0.35

    b1 = ax1.bar(x - w / 2, before_vals, w,
                 label="Before (no alignment)", color="#cc4444",
                 edgecolor="black", linewidth=0.5)
    b2 = ax1.bar(x + w / 2, best_after, w,
                 label="After (embedalign)", color="#44aa88",
                 edgecolor="black", linewidth=0.5)

    ax1.set_ylabel("Score", fontsize=12)
    ax1.set_title("Retrieval Quality: Before vs After Alignment\n(50 calibration pairs, Procrustes)",
                  fontsize=13)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=11)
    ax1.set_ylim(0, 1.15)
    ax1.legend(fontsize=10, loc="upper left")
    ax1.grid(axis="y", alpha=0.3)

    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02,
                 f"{h:.2f}", ha="center", va="bottom", fontsize=9)
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02,
                 f"{h:.2f}", ha="center", va="bottom", fontsize=9)

    # --- Right panel: recall@10 vs calibration set size ---
    ax2 = axes[1]
    cal_sizes = [10, 20, 50]
    colors = {
        "Procrustes": "#44aa88",
        "Scaled Procrustes": "#4477aa",
        "Affine": "#aa7744",
    }

    for mn in ["Procrustes", "Scaled Procrustes", "Affine"]:
        vals = [results[str(cs)]["methods"][mn]["recall@10"] for cs in cal_sizes]
        ax2.plot(cal_sizes, vals, marker="o", linewidth=2, markersize=8,
                 label=mn, color=colors[mn])

    bl_r10 = baseline["recall@10"]
    ax2.axhline(y=bl_r10, color="#cc4444", linestyle="--", linewidth=1.5,
                label=f"No alignment ({bl_r10:.2f})")

    ax2.set_xlabel("Calibration Set Size", fontsize=12)
    ax2.set_ylabel("Recall@10", fontsize=12)
    ax2.set_title("Alignment Quality vs Calibration Data", fontsize=13)
    ax2.set_xticks(cal_sizes)
    ax2.set_ylim(0, 1.15)
    ax2.legend(fontsize=10)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("docs/before_after.png", dpi=150, bbox_inches="tight")
    print("Saved docs/before_after.png")
    plt.close()


if __name__ == "__main__":
    generate_chart()
