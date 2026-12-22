#!/usr/bin/env python
"""
04_plot.py - Supplementary figures for the cross-tissue TISCOPE projection.

Parametric over the query-dataset list, so one script serves the 2-tissue
(MOSTA+LISTA) and 3-tissue (+Heart) runs. With original defaults it reproduces
the 5 figures from main.ipynb; pass --figures umap,violin for the heart run.

Figures (under {out-dir}/figures/):
  lista_spatial   -> show_query.pdf                        LISTA liver spatial
  mosta_spatial   -> show_query_brain.pdf                  MOSTA brain spatial
  umap            -> umap_umap_projection.pdf              UMAP, ref vs each query
  mosta_predicted -> show_MOSTA_predicted_label.pdf        predicted labels on brain map
  violin          -> predicted_label_uncertainty_violin.pdf per-cell HLCA kNN uncertainty
                     + Mann-Whitney U p vs query_MOSTA (also metrics/mannwhitney_u.csv)

Mirrors main.ipynb (cells 3-6, 9, 15-16). Filenames kept identical to the
original figures so they drop into the manuscript unchanged.

Usage:
    # original 5 figures
    conda run -n tiscope python 04_plot.py
    # 3-tissue (heart) run -> results_heart/, UMAP + 3-way violin only
    conda run -n tiscope python 04_plot.py \
        --projection ./results/adata_projection_MOSTA_LISTA_heart.h5ad \
        --query-pred results_heart/adata_query_predictions.h5ad \
        --out-dir results_heart --query-datasets MOSTA,LISTA,Heart \
        --figures umap,violin
"""

import argparse
import logging
import sys
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import mannwhitneyu
import seaborn as sns

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
LISTA_PATH = "../../../data/external/figure5/LISTA/All_stage_expression_stereo-seq.h5ad"
MOSTA_PATH = "../../../data/external/figure5/MOSTA/Mouse_brain_cell_bin.h5ad"

WORK_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = WORK_DIR / "results"
DEFAULT_PROJECTION = DEFAULT_OUT_DIR / "adata_projection_MOSTA_LISTA.h5ad"
DEFAULT_QUERY_PRED = DEFAULT_OUT_DIR / "adata_query_predictions.h5ad"

LABEL_COL = "tissue"
UNCERTAINTY_THRESHOLD = 0.5  # cells above -> "Uncertain"; uncertainty metric swapped in 2026-08-26

GREY = "#BDBDBD"
QUERY_COLORS = {"MOSTA": "#CE4F00", "LISTA": "#1BA5DC", "Heart": "#2E8B57"}  # +Heart 2026-08-12
VIOLIN_TEST_REF = "MOSTA"  # violin MWU reference: in-distribution query vs each other (2026-10-08)

ALL_FIGURES = ["lista_spatial", "mosta_spatial", "umap", "mosta_predicted", "violin"]


def parse_query_datasets(s):
    datasets = [d.strip() for d in s.split(",") if d.strip()]
    missing = [d for d in datasets if d not in QUERY_COLORS]
    if missing:
        raise argparse.ArgumentTypeError(
            f"No color defined for query dataset(s) {missing}; "
            f"add them to QUERY_COLORS: {list(QUERY_COLORS)}"
        )
    return datasets


def projection_meta(query_datasets):
    """Role order + colors for the given query datasets."""
    order = ["reference_MBSA"] + [f"query_{d}" for d in query_datasets]
    colors = [GREY] + [QUERY_COLORS[d] for d in query_datasets]
    return order, colors


def setup_plotting(out_dir):
    plt.rcParams["axes.unicode_minus"] = False
    plt.rc("font", family="Helvetica")
    plt.rcParams["pdf.fonttype"] = 42
    sc.settings.verbosity = 3
    sc.set_figure_params(dpi=80, facecolor="w", frameon=True, figsize=(4, 4), dpi_save=300)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(out_dir / "04_plot.log", mode="w")],
    )
    return fig_dir


def load_lista():
    adata = sc.read(LISTA_PATH)
    adata.obs["slice"] = adata.obs["Sample"].copy()
    adata.obs["region"] = adata.obs["annotation"].copy()
    adata.obsm["spatial"] = np.asarray(adata.obsm["spatial"])
    adata.uns["Sample_colors"] = [QUERY_COLORS["LISTA"]] * adata.obs["Sample"].nunique()
    return adata


def load_mosta():
    adata = sc.read(MOSTA_PATH)
    adata.obs["region"] = adata.obs["annotation"].copy()
    adata.obs["slice"] = "Mouse_brain_cell_bin"
    adata.uns["slice_colors"] = [QUERY_COLORS["MOSTA"]]
    return adata


def fig_query_lista(fig_dir):
    log = logging.getLogger(__name__); log.info("Plotting LISTA spatial ...")
    adata = load_lista()
    sc.pl.spatial(adata, color=["Sample", "annotation"], spot_size=1, ncols=1, show=False)
    plt.savefig(fig_dir / "show_query.pdf", bbox_inches="tight"); plt.close()


def fig_query_mosta(fig_dir):
    log = logging.getLogger(__name__); log.info("Plotting MOSTA spatial ...")
    adata = load_mosta()
    sc.pl.spatial(adata, color=["slice", "annotation"], spot_size=100, show=False)
    plt.savefig(fig_dir / "show_query_brain.pdf", bbox_inches="tight"); plt.close()


def fig_projection_umap(projection_h5ad, query_datasets, fig_dir):
    log = logging.getLogger(__name__); log.info("Plotting projection UMAP ...")
    adata = ad.read_h5ad(projection_h5ad)
    order, colors = projection_meta(query_datasets)
    projection_map = {d: f"query_{d}" for d in query_datasets}
    adata.obs["projection"] = (
        adata.obs[LABEL_COL].map(lambda x: projection_map.get(x, "reference_MBSA"))
        .astype("category").cat.reorder_categories(order)
    )
    adata.uns["projection_colors"] = colors
    sc.pl.umap(adata, color=["projection"], show=False)
    plt.savefig(fig_dir / "umap_umap_projection.pdf", bbox_inches="tight"); plt.close()


def fig_mosta_predicted(query_pred, fig_dir):
    log = logging.getLogger(__name__); log.info("Plotting MOSTA predicted labels ...")
    adata_query = ad.read_h5ad(query_pred)
    adata_query.obs["predicted_label_confident"] = adata_query.obs["predicted_label"].astype(object)
    high = adata_query.obs["predicted_label_uncertainty"] > UNCERTAINTY_THRESHOLD
    adata_query.obs.loc[high, "predicted_label_confident"] = "Uncertain"
    mosta = adata_query[adata_query.obs["projection"] == "query_MOSTA"].copy()
    sc.pl.spatial(mosta, color=["predicted_label_confident", "predicted_label_uncertainty"],
                  ncols=1, spot_size=50, show=False)
    plt.savefig(fig_dir / "show_MOSTA_predicted_label.pdf", bbox_inches="tight"); plt.close()


def format_pvalue(p):
    # Asymptotic MWU p underflows double precision at ~50k-vs-165k cells; report a floor (2026-10-08)
    if p == 0.0:
        return "p < 1e-300"
    return f"p = {p:.1e}"


def fig_uncertainty_violin(query_pred, query_datasets, fig_dir):
    log = logging.getLogger(__name__)
    log.info("Plotting uncertainty violin ...")

    adata_query = ad.read_h5ad(query_pred)

    order = [f"query_{d}" for d in query_datasets]
    palette = [QUERY_COLORS[d] for d in query_datasets]

    ax = sns.violinplot(
        data=adata_query.obs,
        x="projection",
        y="predicted_label_uncertainty",
        hue="projection",
        palette=palette,
        order=order,
        hue_order=order,
    )
    ax.set_xlabel("Projection")
    ax.set_xticklabels(
        ax.get_xticklabels(),
        rotation=30,
        ha="right",
        rotation_mode="anchor",
    )
    ax.set_ylabel("Predicted Label Uncertainty")
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + 0.14 * (ymax - ymin))  # headroom for p-value labels (2026-10-08)
    y_label = ymax + 0.03 * (ymax - ymin)

    # Two-sided Mann-Whitney U on per-cell uncertainty: test-reference query
    # (in-distribution) vs each other query; p annotated above each violin and
    # exact values written to metrics/mannwhitney_u.csv (2026-10-08)
    ref_key = f"query_{VIOLIN_TEST_REF}"
    obs = adata_query.obs
    if ref_key not in order:
        log.warning(f"Violin test reference {ref_key!r} not among query datasets; skipping test")
    else:
        ref_vals = obs.loc[obs["projection"] == ref_key, "predicted_label_uncertainty"].to_numpy()
        rows = []
        for d, key in zip(query_datasets, order):
            if key == ref_key:
                continue
            other_vals = obs.loc[obs["projection"] == key, "predicted_label_uncertainty"].to_numpy()
            u_stat, p_val = mannwhitneyu(ref_vals, other_vals, alternative="two-sided")
            log.info(f"Mann-Whitney U {ref_key} vs {key}: U={u_stat:.4e}, {format_pvalue(p_val)}")
            rows.append({"ref": ref_key, "dataset": key, "n_ref": ref_vals.size,
                         "n_query": other_vals.size, "U": u_stat, "p": p_val})
            ax.text(order.index(key), y_label, f"vs {ref_key}\n{format_pvalue(p_val)}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_title(f"Two-sided Mann-Whitney U vs {ref_key}", fontsize=9)
        metrics_dir = fig_dir.parent / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(metrics_dir / "mannwhitney_u.csv", index=False)
        log.info(f"Wrote MWU metrics: {metrics_dir / 'mannwhitney_u.csv'}")

    plt.savefig(
        fig_dir / "predicted_label_uncertainty_violin.pdf",
        bbox_inches="tight",
        dpi=300,
    )
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--projection", type=Path, default=DEFAULT_PROJECTION)
    parser.add_argument("--query-pred", type=Path, default=DEFAULT_QUERY_PRED)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--query-datasets", type=parse_query_datasets, default=["MOSTA", "LISTA"])
    parser.add_argument("--figures", type=lambda s: [t.strip() for t in s.split(",") if t.strip()],
                        default=ALL_FIGURES,
                        help=f"Comma-separated subset of {ALL_FIGURES} (default: all).")
    args = parser.parse_args()

    log = logging.getLogger(__name__)
    fig_dir = setup_plotting(args.out_dir)
    log.info(f"Query datasets: {args.query_datasets} | figures: {args.figures} | out: {args.out_dir}")

    for fig in args.figures:
        if fig == "lista_spatial":
            fig_query_lista(fig_dir)
        elif fig == "mosta_spatial":
            fig_query_mosta(fig_dir)
        elif fig == "umap":
            fig_projection_umap(args.projection, args.query_datasets, fig_dir)
        elif fig == "mosta_predicted":
            fig_mosta_predicted(args.query_pred, fig_dir)
        elif fig == "violin":
            fig_uncertainty_violin(args.query_pred, args.query_datasets, fig_dir)
        else:
            log.warning(f"Unknown figure '{fig}'; skipping. Valid: {ALL_FIGURES}")
    log.info(f"Figures written to {fig_dir}")


if __name__ == "__main__":
    main()
