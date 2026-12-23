"""AB/AD mapping-time dumbbell figure.

Transcribed from AB_AD.ipynb cells 4-8 (2026-11-27); reads the local copies of
the four mapping-time txts and writes AB_AD_mapping_time_comparison.pdf.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(TASK_DIR, "../../../data/figure3/runtime", "ab_ad")
FIGURES_DIR = os.path.join(TASK_DIR, "figures")


def load_data(results_dir):
    rows = []
    for dset in ["AB", "AD"]:
        for meth in ["tiscope", "nichecompass"]:
            infile = os.path.join(results_dir, f"{dset}_{meth}_mapping_times.txt")
            times = [float(l.strip()) for l in open(infile).readlines()[1:]]
            rows.append({"dataset": dset, "method": meth, "time": times[0]})
    df = pd.DataFrame(rows)
    piv = df.pivot(index="dataset", columns="method", values="time")[["tiscope", "nichecompass"]]
    piv.columns = ["TISCOPE", "NicheCompass"]
    piv[:] = piv.values / 60  # minutes
    return piv


def plot_dumbbell(piv, outfile):
    sns.reset_defaults()
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.family"] = "Helvetica"

    plt.figure(figsize=(3, 4), dpi=80)
    x_range = np.arange(1, len(piv.index) + 1)
    colors = np.where(piv["NicheCompass"] > piv["TISCOPE"], "#d9d9d9", "#d57883")
    plt.vlines(x=x_range, ymin=piv["TISCOPE"], ymax=piv["NicheCompass"], color=colors, lw=5)
    plt.scatter(x_range, piv["TISCOPE"], color="#8fc31f", s=100, label="TISCOPE", zorder=3, marker="o")
    plt.scatter(
        x_range, piv["NicheCompass"], color="#2ea7e0", s=100, label="NicheCompass", zorder=3,
        marker="x", linewidths=3,
    )
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": "Arial"}):
        for idx, x in zip(piv.index, x_range):
            y = piv.loc[idx, "TISCOPE"]
            speedup = piv.loc[idx, "NicheCompass"] / piv.loc[idx, "TISCOPE"]
            plt.text(x + 0.1, y, f"{speedup:.2f}×", fontsize=10, color="k", va="center")

    plt.xticks(x_range, piv.index)
    plt.xlabel("")
    plt.ylabel("Spatial projection runtime (min)")
    plt.xlim(0.4, 2.6)
    plt.legend(ncol=1, bbox_to_anchor=(1.0, 1.01), loc="lower right", frameon=False)
    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)
    plt.grid(False)
    plt.gcf().savefig(outfile, dpi=144, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    parser.add_argument("--out-dir", default=FIGURES_DIR)
    args = parser.parse_args()

    piv = load_data(args.results_dir)
    print(piv.assign(speedup=piv["NicheCompass"] / piv["TISCOPE"]))
    plot_dumbbell(piv, os.path.join(args.out_dir, "AB_AD_mapping_time_comparison.pdf"))
    print(f"Figure written to {args.out_dir}")
