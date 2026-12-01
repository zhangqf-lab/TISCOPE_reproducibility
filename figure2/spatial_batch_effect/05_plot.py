#!/usr/bin/env python
"""
05_plot.py - Render all evaluation figures from saved runs + predictions.

Per run: umap_label (unified label colors), umap_slice, spatial plot of the
perturbed slice_1 (deformed/cropped coordinates are saved in the run adata),
confusion matrix (shared cells, from predictions.npz written by 04), and the
transferred-label spatial plot. Reads only saved artifacts - palette/figure
changes never require re-evaluation (decoupled 2026-11-24).

Figure wording uses slice names (slice_0/slice_1), never ref/query: these are
integration experiments (TISCOPE_integration on the joint pair).

Usage (tiscope env):
    python 05_plot.py --dataset heart_merfish --experiment partial [--source tiscope]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    get_dataset, get_experiment, sweep_values_for, run_name, RUN_SOURCES,
    build_label_colors,
)


def setup_plotting():
    plt.rcParams.update({
        "font.family": "Helvetica",
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
    })
    sc._settings.settings._vector_friendly = True


def save_fig(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y_true, y_pred, labels, save_path):
    """Normalized confusion matrix over shared labels with Blues colormap."""
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    n = len(labels)
    figsize = (max(4, n * 0.5), max(4, n * 0.5))
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    disp = ConfusionMatrixDisplay(cm, display_labels=labels)
    disp.plot(ax=ax, xticks_rotation=90, cmap="Blues", values_format=".2f")
    ax.set_title("Label Transfer Confusion Matrix")
    fig.tight_layout()
    save_fig(fig, save_path)


def main():
    setup_plotting()

    parser = argparse.ArgumentParser(description="Plot saved runs")
    parser.add_argument("--dataset", required=True, choices=["sagittal3", "heart_merfish"])
    parser.add_argument("--experiment", required=True, choices=["deformation", "partial"])
    parser.add_argument("--source", default="tiscope", choices=list(RUN_SOURCES),
                        help="Which pipeline's saved runs to plot")
    args = parser.parse_args()

    ds_cfg = get_dataset(args.dataset)
    exp_cfg = get_experiment(args.experiment)
    exp_dir = ds_cfg["results_dir"] / args.experiment
    src = RUN_SOURCES[args.source]

    log_suffix = "" if args.source == "tiscope" else f"_{args.source}"
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(exp_dir / f"05_plot{log_suffix}.log", mode="w")],
    )
    log = logging.getLogger(__name__)
    log.info(f"Dataset: {ds_cfg['name']}, experiment: {args.experiment}, source: {args.source}")

    with open(exp_dir / "preprocess_metadata.json") as f:
        meta = json.load(f)
    label_col, slice_col = meta["label_col"], meta["slice_col"]
    ref_slice, query_slice = meta["ref_slice"], meta["query_slice"]
    spot_size = meta["spot_size"]

    # Unified label colors from the base pair's full category set
    base = ad.read_h5ad(exp_dir / "base_pair.h5ad")
    label_colors = build_label_colors(base.obs[label_col].astype("category").cat.categories)
    del base

    out_root = exp_dir / src["out_root"]
    transferred_dir = out_root / "figures" / "transferred_labels"
    transferred_dir.mkdir(parents=True, exist_ok=True)

    for v in sweep_values_for(args.experiment, exp_cfg, args.source):
        name = run_name(args.experiment, v)
        run_path = exp_dir / src["runs_dir"] / name / src["run_adata"]
        pred_path = out_root / name / "predictions.npz"
        if not run_path.exists() or not pred_path.exists():
            missing = "run adata" if not run_path.exists() else "predictions.npz (run 04 first)"
            log.warning(f"Skipping {name}: {missing} not found")
            continue

        log.info(f"=== {name} ===")
        adata = ad.read_h5ad(run_path)
        adata.obs[label_col] = adata.obs[label_col].astype("category")
        out_dir = out_root / name
        out_dir.mkdir(parents=True, exist_ok=True)

        # UMAP (NicheCompass adatas need recomputation from the nc latent)
        if src["recompute_umap"] or "X_umap" not in adata.obsm:
            log.info("  Computing UMAP...")
            nk = src.get("neighbors_key", "eval")
            sc.pp.neighbors(adata, use_rep=src["latent_key"], key_added=nk)
            sc.tl.umap(adata, neighbors_key=nk)

        fig, ax = plt.subplots(1, 1, figsize=(4, 4))
        sc.pl.umap(adata, color=label_col, palette=label_colors, ax=ax, show=False,
                   title=f"{name} - Labels")
        save_fig(fig, out_dir / "umap_label.pdf")
        fig, ax = plt.subplots(1, 1, figsize=(4, 4))
        sc.pl.umap(adata, color=slice_col, ax=ax, show=False, title=f"{name} - Slice")
        save_fig(fig, out_dir / "umap_slice.pdf")
        log.info("  UMAPs saved")

        # Spatial plot of the perturbed slice_1 (coords saved with the run);
        # baselines (noise=0 / ratio=1) have no perturbed geometry to show
        is_query = adata.obs[slice_col].astype(str) == query_slice
        title = None
        if args.experiment == "deformation":
            if v > 0.0:
                title = f"{query_slice} deformed (noise={v})"
        elif v < 1.0:
            title = f"{query_slice} ({name})"
        if title is not None:
            adata_q = adata[is_query].copy()
            fig, ax = plt.subplots(1, 1, figsize=(4, 4))
            sc.pl.spatial(adata_q, color=label_col, palette=label_colors,
                          spot_size=spot_size, ax=ax, show=False, title=title)
            save_fig(fig, out_dir / "spatial_query.pdf")
            log.info("  Perturbed query spatial saved")

        # Confusion matrix from 04's predictions (shared cells)
        preds = np.load(pred_path, allow_pickle=False)
        shared_labels = list(preds["shared_labels"])
        y_true_e = preds["y_true"][preds["shared_mask"]]
        y_pred_e = preds["y_pred"][preds["shared_mask"]]
        plot_confusion(y_true_e, y_pred_e, shared_labels, out_dir / "confusion.pdf")
        log.info("  Confusion matrix saved")

        # Transferred labels on slice_1 (y_pred ordered as adata[~is_ref], see 04)
        adata_query = adata[~(adata.obs[slice_col].astype(str) == ref_slice)].copy()
        y_pred = preds["y_pred"].astype(object)
        adata_query.obs["transferred_label"] = pd.Categorical(y_pred)
        adata_query.obs["transferred_label"] = adata_query.obs["transferred_label"].cat.set_categories(
            adata.obs[label_col].cat.categories
        )
        fig, ax = plt.subplots(1, 1, figsize=(5, 4))
        sc.pl.spatial(adata_query, color="transferred_label", palette=label_colors,
                      spot_size=spot_size, title=f"{query_slice} transferred ({name})",
                      ax=ax, show=False)
        save_fig(fig, transferred_dir / src["transferred_name"].format(run=name))
        log.info("  Transferred label plot saved")

    log.info("Done.")


if __name__ == "__main__":
    main()
