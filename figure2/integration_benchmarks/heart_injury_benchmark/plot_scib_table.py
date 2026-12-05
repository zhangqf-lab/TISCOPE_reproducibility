"""Batch-correction-only scib table plots (scaled + raw variants).

Follows the active cells of Benchmark/SCIB_Plots_heart.ipynb (2026-09-03):
the 4 batch-correction metrics displayed as circle cells (PRGn normed cmap)
with an "Avg. Batch correction" bar column (YlGnBu_r), rows sorted by the
average descending; Helvetica, fonttype 42, tight pdf. OPS is excluded (batch
correction only). Two outputs: the notebook's MinMax-scaled table and a raw
unscaled variant (its commented noscale branch) — Avg. Batch correction is
the mean of the scaled / raw values respectively. Values come from
results/metrics_all.csv; row height slightly reduced 2026-09-05.
"""

import argparse
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plottable import ColumnDefinition, Table
from plottable.cmap import normed_cmap
from plottable.plots import bar
from sklearn.preprocessing import MinMaxScaler

TASK_DIR = os.path.dirname(os.path.abspath(__file__))

METRIC_COLS = ["Silhouette batch", "iLISI", "KBET", "Graph connectivity"]
AVG_COL = "Avg. Batch correction"
_METRIC_TYPE = "Metric Type"
_AGGREGATE_SCORE = "Aggregate score"
ROW_H = 0.65  # inches per method row (slightly reduced, 2026-09-05)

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


def build_table(df, out):
    """Render one plottable table (df = metric rows, values as displayed)."""
    df = df.copy()
    df[AVG_COL] = df.mean(axis=1).values
    df = df.T
    df[_METRIC_TYPE] = ["Batch correction"] * (df.shape[0] - 1) + [_AGGREGATE_SCORE]
    df = df.T

    cmap_fn = lambda col_data: normed_cmap(col_data, cmap=mpl.cm.PRGn, num_stds=2.5)
    plot_df = df.drop(_METRIC_TYPE, axis=0)
    plot_df = plot_df.sort_values(by=AVG_COL, ascending=False).astype(np.float64)
    plot_df["Method"] = plot_df.index

    score_cols = df.columns[df.loc[_METRIC_TYPE] == _AGGREGATE_SCORE]
    other_cols = df.columns[df.loc[_METRIC_TYPE] != _AGGREGATE_SCORE]
    column_definitions = [
        ColumnDefinition("Method", width=1.5, textprops={"ha": "left", "weight": "bold"}),
    ]
    column_definitions += [
        ColumnDefinition(
            col,
            title=col.replace(" ", "\n", 1),
            width=1,
            textprops={"ha": "center", "bbox": {"boxstyle": "circle", "pad": 0.25}},
            cmap=cmap_fn(plot_df[col]),
            group=df.loc[_METRIC_TYPE, col],
            formatter="{:.2f}",
        )
        for col in other_cols
    ]
    column_definitions += [
        ColumnDefinition(
            col,
            width=1,
            title=col.replace(" ", "\n", 1),
            plot_fn=bar,
            plot_kw={
                "cmap": mpl.cm.YlGnBu_r,
                "plot_bg_bar": False,
                "annotate": True,
                "height": 0.9,
                "formatter": "{:.2f}",
            },
            group=df.loc[_METRIC_TYPE, col],
            border="left" if i == 0 else None,
        )
        for i, col in enumerate(score_cols)
    ]

    with mpl.rc_context({"svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=(len(df.columns) * 1 + 1.8, 1 + ROW_H * len(df)))
        Table(
            plot_df,
            cell_kw={"linewidth": 0, "edgecolor": "k"},
            column_definitions=column_definitions,
            ax=ax,
            row_dividers=True,
            footer_divider=True,
            textprops={"fontsize": 9, "ha": "center"},
            row_divider_kw={"linewidth": 1, "linestyle": (0, (1, 5))},
            col_label_divider_kw={"linewidth": 1, "linestyle": "-"},
            column_border_kw={"linewidth": 1, "linestyle": "-"},
            index_col="Method",
        ).autoset_fontcolors(colnames=plot_df.columns)

        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out, facecolor=ax.get_facecolor(), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=os.path.join(TASK_DIR, "results/metrics_all.csv"))
    ap.add_argument("--outdir", default=os.path.join(TASK_DIR, "figures"))
    args = ap.parse_args()

    plt.rcParams["font.family"] = "Helvetica"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["svg.fonttype"] = "none"

    df = pd.read_csv(args.csv, index_col=0).rename(index=NAME_MAP)
    # new methods with unfinished metrics (NaN rows) drop out until complete
    missing = df[df[METRIC_COLS].isna().any(axis=1)].index.tolist()
    if missing:
        print(f"[skip] no batch metrics yet: {missing}")
    df = df[df[METRIC_COLS].notna().all(axis=1)][METRIC_COLS].astype(float)

    scaled = pd.DataFrame(
        MinMaxScaler().fit_transform(df), columns=df.columns, index=df.index
    )
    build_table(scaled, os.path.join(args.outdir, "scib_results_heart_injury_batch.pdf"))
    build_table(df, os.path.join(args.outdir, "scib_results_heart_injury_batch_raw.pdf"))


if __name__ == "__main__":
    main()
