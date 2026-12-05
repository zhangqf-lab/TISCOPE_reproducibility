"""OPS bar plot across all benchmarked methods.

Reads OPS from results/metrics_all.csv (ours: 1 - overcorrection_score on
each method's UMAP, n_neighbors=100; the colleague's ops_colleague column is
reference only and not plotted). TISCOPE #8fc31f, every other method gray
(2026-09-05). Horizontal bars sorted ascending (best on top), value labels
at the bar ends, Helvetica / fonttype 42 / 300 dpi / tight pdf.
"""

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

TASK_DIR = os.path.dirname(os.path.abspath(__file__))

COLOR_TISCOPE = "#8fc31f"
COLOR_OTHER = "#b0b0b0"

# display names matching plot_umaps.py NEW_METHODS (2026-09-05)
NAME_MAP = {
    "pca": "PCA",
    "scarches": "scArches",
    "scalex": "SCALEX",
    "scgpt_zeroshot": "scGPT (zs)",
    "scgpt_finetune": "scGPT (ft)",
    "nicheformer_zeroshot": "Nicheformer (zs)",
    "nicheformer_finetune": "Nicheformer (ft)",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=os.path.join(TASK_DIR, "results/metrics_all.csv"))
    ap.add_argument("--out", default=os.path.join(TASK_DIR, "figures/ops_bars.pdf"))
    args = ap.parse_args()

    plt.rcParams["font.family"] = "Helvetica"
    plt.rcParams["pdf.fonttype"] = 42

    df = pd.read_csv(args.csv, index_col=0).rename(index=NAME_MAP)
    ops = df["OPS"].dropna().sort_values()  # ascending: best ends up on top

    colors = [COLOR_TISCOPE if m == "TISCOPE" else COLOR_OTHER for m in ops.index]
    fig, ax = plt.subplots(figsize=(4.5, 0.32 * len(ops) + 0.9))
    bars = ax.barh(ops.index, ops.values, color=colors, height=0.7)
    for b, v in zip(bars, ops.values):
        ax.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                va="center", ha="left", fontsize=8)
    ax.set_xlabel("OPS", fontsize=10)
    ax.set_xlim(0, 1.0)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.out} ({len(ops)} methods)")


if __name__ == "__main__":
    main()
