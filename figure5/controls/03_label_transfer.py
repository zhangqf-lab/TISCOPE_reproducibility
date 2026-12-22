#!/usr/bin/env python
"""
03_label_transfer.py - HLCA weighted-kNN label transfer from reference atlas to query cells.

Reads the TISCOPE projection (reference + query in a shared latent). Transfers
atlas tissue labels to the query cells with the HLCA label-transfer functions
(Sikkema et al. 2023, Nat Genet), adapted from HLCA_label_transfer.py:
the k nearest reference cells vote with an adaptive Gaussian kernel, and every
query cell x gets

    sigma_x = std(d_1..d_k)                  distances to the k NN in the latent
    w_j     = exp(-d_j / (2/sigma_x)^2) / sum_j' exp(-d_j' / (2/sigma_x)^2)
    P_x(L)  = sum of w_j over neighbors with label L
    U(x)    = 1 - max_L P_x(L)               uncertainty, in [0, 1]

Replaces the previous sklearn 1/d-weighted kNN + max-vote confidence (2026-08-26);
the reported metric is now the uncertainty alone. Comparing in-distribution
(brain) vs out-of-distribution (liver/heart) query tissues is the study
figure produced in 04_plot.py.

Parametric over the set of query datasets so the same script serves the 2-tissue
(MOSTA+LISTA) and 3-tissue (+Heart) projections; defaults reproduce the original
2-tissue run. Mirrors main.ipynb (cells 7-13).

Usage:
    # original 2-tissue run
    conda run -n tiscope python 03_label_transfer.py
    # 3-tissue (heart) run on the new projection -> results_heart/
    conda run -n tiscope python 03_label_transfer.py \
        --projection ./results/adata_projection_MOSTA_LISTA_heart.h5ad \
        --out-dir results_heart --query-datasets MOSTA,LISTA,Heart
"""

import argparse
import logging
import sys
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

# HLCA label transfer (same dir; on sys.path when this script is run directly)
from HLCA_label_transfer import weighted_knn_trainer, weighted_knn_transfer

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
WORK_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = WORK_DIR / "results"
DEFAULT_PROJECTION = DEFAULT_OUT_DIR / "adata_projection_MOSTA_LISTA.h5ad"

LATENT_KEY = "latent"
LABEL_COL = "tissue"          # atlas tissue/region for ref cells; dataset name for query
KNN_K = 50                    # HLCA n_neighbors (replaces k=20 sklearn kNN, 2026-08-26)
MAX_REF_SAMPLES = 100_000     # cap reference cells for tractable kNN fitting
SEED = 3407                   # seed for reference subsampling (reproducible 2026-08-12)

GREY = "#BDBDBD"
# One color per query dataset; role label is f"query_{dataset}" 2026-08-12
QUERY_COLORS = {"MOSTA": "#CE4F00", "LISTA": "#1BA5DC", "Heart": "#2E8B57"}


def label_transfer(adata, is_ref, latent_key, label_col, knn_k, max_ref_samples, seed):
    """HLCA weighted-kNN label transfer: adaptive-kernel neighbor vote + uncertainty.

    Thin adapter around weighted_knn_trainer/weighted_knn_transfer from
    HLCA_label_transfer.py (adapted); adds the reference subsampling
    and returns plain arrays (2026-08-26).
    """
    adata_ref = adata[is_ref].copy()
    adata_query = adata[~is_ref]

    query_idx = adata_query.obs.index.to_numpy()

    if adata_ref.n_obs > max_ref_samples and max_ref_samples > 0:
        rng = np.random.default_rng(seed)
        idx = rng.choice(adata_ref.n_obs, size=max_ref_samples, replace=False)
        adata_ref = adata_ref[idx].copy()
        logging.info(f"Subsampled reference to {max_ref_samples} cells")

    logging.info(f"Fitting HLCA kNN (k={knn_k}) on {adata_ref.n_obs} reference cells ...")
    knn_model = weighted_knn_trainer(adata_ref, latent_key, label_col, n_neighbors=knn_k)

    # HLCA's per-cell df.iloc[i][j] writes are chained assignment: correct on
    # pandas <3 (env has 2.3.2), warns, breaks under pandas-3 CoW (2026-08-26)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        pred_labels, uncert = weighted_knn_transfer(
            adata_query, latent_key, adata_ref.obs, label_col, knn_model,
            pred_unknown=False, mode="package",
        )

    y_pred = pred_labels[label_col].to_numpy()
    y_uncert = pd.to_numeric(uncert[label_col]).to_numpy()
    classes = np.unique(adata_ref.obs[label_col])
    logging.info(f"Predicted tissue labels for {len(y_pred)} query cells")
    return y_pred, y_uncert, query_idx, classes


def parse_query_datasets(s):
    datasets = [d.strip() for d in s.split(",") if d.strip()]
    missing = [d for d in datasets if d not in QUERY_COLORS]
    if missing:
        raise argparse.ArgumentTypeError(
            f"No color defined for query dataset(s) {missing}; "
            f"add them to QUERY_COLORS: {list(QUERY_COLORS)}"
        )
    return datasets


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--projection", type=Path, default=DEFAULT_PROJECTION,
        help="Projection h5ad (default: 02_project.py output; repoint to a "
             "precomputed atlas file to reproduce the exact paper figures).",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="Output directory (default: results/).")
    parser.add_argument("--query-datasets", type=parse_query_datasets,
                        default=["MOSTA", "LISTA"],
                        help="Comma-separated query dataset names as they appear "
                             "in obs['tissue'] (default: MOSTA,LISTA).")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = out_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(out_dir / "03_label_transfer.log", mode="w")],
    )
    log = logging.getLogger(__name__)
    log.info(f"Query datasets: {args.query_datasets}")
    log.info(f"Output dir: {out_dir}")

    # Role map / order / colors derived from the query-dataset list
    projection_map = {d: f"query_{d}" for d in args.query_datasets}
    projection_order = ["reference_MBSA"] + [f"query_{d}" for d in args.query_datasets]
    projection_colors = [GREY] + [QUERY_COLORS[d] for d in args.query_datasets]

    log.info(f"Loading projection: {args.projection}")
    adata = ad.read_h5ad(args.projection)

    # Three-role+ projection label (overwrites the 2-class 'projection' from TISCOPE)
    adata.obs["projection"] = (
        adata.obs[LABEL_COL].map(lambda x: projection_map.get(x, "reference_MBSA"))
        .astype("category").cat.reorder_categories(projection_order)
    )
    adata.uns["projection_colors"] = projection_colors

    is_ref = adata.obs["projection"] == "reference_MBSA"
    log.info(f"reference={is_ref.sum()}, query={(~is_ref).sum()}")

    y_pred, y_uncert, query_idx, classes = label_transfer(
        adata, is_ref, LATENT_KEY, LABEL_COL, KNN_K, MAX_REF_SAMPLES, SEED,
    )

    adata_query = adata[query_idx, :].copy()
    adata_query.obs["predicted_label"] = pd.Categorical(y_pred, categories=classes)
    adata_query.obs["predicted_label_uncertainty"] = y_uncert
    out_query = out_dir / "adata_query_predictions.h5ad"
    adata_query.write_h5ad(out_query)
    log.info(f"Wrote query predictions: {out_query}")

    # Mean uncertainty per projection role (brain vs liver vs heart) — study metric
    summary = (
        adata_query.obs.groupby("projection", observed=True)["predicted_label_uncertainty"]
        .agg(["mean", "median", "count"]).reset_index()
    )
    summary.to_csv(metrics_dir / "label_transfer_uncertainty.csv", index=False)
    log.info(f"Uncertainty by projection:\n{summary.to_string(index=False)}")


if __name__ == "__main__":
    main()
