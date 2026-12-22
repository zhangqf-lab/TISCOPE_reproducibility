"""Report dataset sources and cell counts by tissue and condition for Figure 6a–b."""
import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anndata.io import read_elem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, default=Path("../../../artifacts/figure6/embedding.h5ad"))
    args = parser.parse_args()
    out = Path("figures")
    out.mkdir(exist_ok=True)
    with h5py.File(args.atlas, "r") as f:
        df = pd.DataFrame({key: read_elem(f["obs"][key]) for key in
                           ["tissue", "condition", "technology", "dataset", "slide_id"]})
    by_study = df.groupby(["tissue", "technology", "dataset", "condition"], observed=True, dropna=False)
    by_study.agg(cells=("slide_id", "size"), slides=("slide_id", "nunique")).to_csv(out / "sources.csv")
    counts = pd.crosstab(df["tissue"], df["condition"])
    counts.to_csv(out / "cell_counts.csv")
    if set(counts.columns) != {"healthy", "tumor"} or counts.to_numpy().sum() != len(df):
        raise ValueError("Check tissue and condition annotations before plotting")
    order = counts.sum(axis=1).sort_values().index
    counts = counts.loc[order]
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7, 5.4), layout="constrained")
    for label, direction, color in [("healthy", -1, "#49899B"), ("tumor", 1, "#CB6555")]:
        ax.barh(y, direction * counts[label] / 1e6, color=color, label=label.title(), height=.72)
    ax.set_yticks(y, [str(t).replace("_", " ").title() for t in order])
    ax.xaxis.set_major_formatter(lambda v, _: f"{abs(v):g}")
    ax.axvline(0, color="#273B45", lw=.7)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Cells (millions)")
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(out / "tissue_counts.pdf")


if __name__ == "__main__":
    main()
