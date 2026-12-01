#!/usr/bin/env python
"""
06_summary.py - Aggregate TISCOPE + NicheCompass metrics and plot sweep curves.

Per dataset x experiment: writes metrics/combined_metrics.csv (long form) and
  - figures/metrics_vs_<xcol>.pdf: 2x2 panels (accuracy, F1 macro, ARI, NMI);
    solid = *_shared (headline), dashed = *_all; TISCOPE #8fc31f / NicheCompass
    #2ea7e0 (method-comparison convention); no gridlines.
  - figures/tiscope_metrics.pdf: TISCOPE-only Accuracy + F1 (shared solid, all
    dashed), metric-type colors as in the old deformation/partial figures.

Usage (tiscope env):
    python 06_summary.py --dataset sagittal3 --experiment partial
"""

import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import get_dataset, RUN_SOURCES

PLOT_METRICS = ["accuracy", "f1_macro", "ARI", "NMI"]
YLABEL = "Shared-label performance"   # TISCOPE-only figure; *_shared only (2026-11-24)
COLORS = {"tiscope": "#8fc31f", "nc": "#2ea7e0"}          # method-comparison convention
TISCOPE_METRIC_COLORS = {"accuracy": "#ff7f0e", "f1_macro": "#1f77b4"}  # accuracy orange / F1 blue (swapped 2026-11-29)


def setup_plotting():
    plt.rcParams.update({"font.family": "Helvetica", "pdf.fonttype": 42})


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    setup_plotting()
    parser = argparse.ArgumentParser(description="Summarize metrics across the sweep")
    parser.add_argument("--dataset", required=True, choices=["sagittal3", "heart_merfish"])
    parser.add_argument("--experiment", required=True, choices=["deformation", "partial"])
    args = parser.parse_args()

    ds_cfg = get_dataset(args.dataset)
    exp_dir = ds_cfg["results_dir"] / args.experiment
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    xcol = "noise_scale" if args.experiment == "deformation" else "overlay_ratio"
    xlabel = "Noise Scale" if args.experiment == "deformation" else "Overlap Ratio"

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(exp_dir / "06_summary.log", mode="w")],
    )
    log = logging.getLogger(__name__)

    tiscope_path = exp_dir / RUN_SOURCES["tiscope"]["summary_path"]
    nc_path = exp_dir / RUN_SOURCES["nichecompass"]["summary_path"]
    if not tiscope_path.exists():
        log.error(f"TISCOPE summary not found: {tiscope_path}. Run 04 first.")
        sys.exit(1)
    tiscope = pd.read_csv(tiscope_path)
    tiscope["method"] = "tiscope"
    log.info(f"TISCOPE: {len(tiscope)} conditions")
    nc = None
    if nc_path.exists():
        nc = pd.read_csv(nc_path)
        nc["method"] = "nc"
        log.info(f"NicheCompass: {len(nc)} conditions (subset)")
    else:
        log.warning(f"NicheCompass summary not found: {nc_path}. Plotting TISCOPE only.")

    keep = [xcol, "method",
            "accuracy_all", "f1_macro_all", "f1_micro_all", "ARI_all", "NMI_all",
            "accuracy_shared", "f1_macro_shared", "f1_micro_shared", "ARI_shared", "NMI_shared"]
    frames = [tiscope[[c for c in keep if c in tiscope.columns]]]
    if nc is not None:
        frames.append(nc[[c for c in keep if c in nc.columns]])
    combined = pd.concat(frames, ignore_index=True).sort_values(["method", xcol])
    combined_path = exp_dir / "metrics" / "combined_metrics.csv"
    combined.to_csv(combined_path, index=False)
    log.info(f"Combined metrics saved to {combined_path}")

    # Method-comparison curves - shared-label metrics only; the shared/all
    # distinction is conveyed by the y-axis label, not the legend (2026-11-24)
    sources = {"tiscope": tiscope, "nc": nc}
    fig, axes = plt.subplots(2, 2, figsize=(9, 9))
    for ax, metric in zip(axes.ravel(), PLOT_METRICS):
        for method, df in sources.items():
            if df is None:
                continue
            d = df.sort_values(xcol)
            ax.plot(d[xcol], d[f"{metric}_shared"], "-", marker="o", markersize=5,
                    linewidth=1.6, color=COLORS[method],
                    label="TISCOPE" if method == "tiscope" else "NicheCompass")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(metric)
        ax.set_ylim(0, 1)
        ax.legend(loc="lower right", fontsize=8, frameon=False)
        despine(ax)
    fig.tight_layout()
    out_pdf = fig_dir / f"metrics_vs_{xcol}.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out_pdf}")

    # TISCOPE-only Accuracy + F1 (metric-type colors, shared-label metrics only)
    fig, ax = plt.subplots(figsize=(4, 3), dpi=80)
    d = tiscope.sort_values(xcol)
    for metric, label in [("accuracy", "Accuracy"), ("f1_macro", "F1 score")]:
        ax.plot(d[xcol], d[f"{metric}_shared"], "-", marker="o", markersize=5,
                linewidth=1.6, color=TISCOPE_METRIC_COLORS[metric], label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(YLABEL)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    despine(ax)
    out_pdf = fig_dir / "tiscope_metrics.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.close(fig)
    log.info(f"Saved {out_pdf}")

    # Log the headline trend
    log.info(f"TISCOPE trend ({xcol} -> acc_shared / f1_macro_shared / acc_all):")
    for _, row in d.iterrows():
        log.info(f"  {row[xcol]}: {row['accuracy_shared']:.4f} / "
                 f"{row['f1_macro_shared']:.4f} / {row['accuracy_all']:.4f}")
    log.info("Done.")


if __name__ == "__main__":
    main()
