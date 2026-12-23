"""Scalability figures: mapping runtime vs query size, TISCOPE vs NicheCompass.

Transcribed from plot.ipynb (2026-11-27); reads the local copies of
mapping_times_*.txt so no canonical run dirs are needed. Produces:
- scalability_mapping_time.pdf  (line plot)
- mapping_time_comparison.pdf   (dumbbell plot with speedup factors)
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(TASK_DIR, "../../../data/figure3/runtime", "scalability")
FIGURES_DIR = os.path.join(TASK_DIR, "figures")

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.family"] = "Helvetica"


def load_data(results_dir):
    frames = []
    for method, label in [("tiscope", "TISCOPE"), ("nichecompass", "NicheCompass")]:
        df = pd.read_csv(os.path.join(results_dir, f"mapping_times_{method}.txt"))
        df["method"] = label
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["time"] = df["time"] / 60  # minutes
    df["nsamp"] = df["nsamp"].astype(int)
    return df


def plot_line(df, outfile):
    df["method"] = pd.Categorical(
        df["method"], categories=["TISCOPE", "NicheCompass"], ordered=True
    )
    fig, ax = plt.subplots(figsize=(4, 3), dpi=80)
    sns.lineplot(
        data=df,
        x="nsamp",
        y="time",
        hue="method",
        style="method",
        markers=True,
        dashes=False,
        palette="tab10",
        markersize=8,
        linewidth=1,
        errorbar=None,
        ax=ax,
    )
    ax.set_xscale("log")
    ax.set_xticks([1e5, 2e5, 5e5, 1e6, 2e6], labels=["100K", "200K", "500K", "1M", "2M"])
    ax.set_xlabel("Downsampled number of cells")
    ax.set_ylabel("Spatial mapping runtime (min)")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=1)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), title="Method")
    ax.set_title("Spatiotemporal mouse brain")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(outfile, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_dumbbell(df, outfile):
    piv = df.pivot(index="nsamp", columns="method", values="time")[["TISCOPE", "NicheCompass"]]

    sns.reset_defaults()
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.family"] = "Helvetica"

    plt.figure(figsize=(5, 4), dpi=80)
    x_range = piv.index.tolist()
    colors = np.where(piv["NicheCompass"] > piv["TISCOPE"], "#d9d9d9", "#d57883")
    plt.vlines(x=x_range, ymin=piv["TISCOPE"], ymax=piv["NicheCompass"], color=colors, lw=5)
    plt.scatter(x_range, piv["TISCOPE"], color="#8fc31f", s=100, label="TISCOPE", zorder=3, marker="o")
    plt.scatter(
        x_range, piv["NicheCompass"], color="#2ea7e0", s=100, label="NicheCompass", zorder=3,
        marker="x", linewidths=3,
    )
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": "Arial"}):
        for nsamp in x_range:
            y = piv.loc[nsamp, "TISCOPE"]
            speedup = piv.loc[nsamp, "NicheCompass"] / piv.loc[nsamp, "TISCOPE"]
            plt.text(nsamp * 1.07, y, f"{speedup:.2f}×", fontsize=10, color="k", va="center")

    ax = plt.gca()
    ax.set_xscale("log")
    ax.set_xticks([1e5, 2e5, 5e5, 1e6, 2e6], labels=["100K", "200K", "500K", "1M", "2M"])
    ax.set_xlabel("Downsampled number of cells")
    ax.set_ylabel("Spatial projection runtime (min)")
    ax.legend(ncol=1, bbox_to_anchor=(1.0, 1.01), loc="lower right", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.gcf().savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    parser.add_argument("--out-dir", default=FIGURES_DIR)
    args = parser.parse_args()

    df = load_data(args.results_dir)
    plot_line(df, os.path.join(args.out_dir, "scalability_mapping_time.pdf"))
    plot_dumbbell(df, os.path.join(args.out_dir, "mapping_time_comparison.pdf"))
    print(f"Figures written to {args.out_dir}")
