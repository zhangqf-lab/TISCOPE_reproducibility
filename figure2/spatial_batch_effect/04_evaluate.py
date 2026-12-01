#!/usr/bin/env python
"""
04_evaluate.py - Unified label-transfer evaluation from saved latents.

kNN (k=20, weights="distance", slice_0 -> slice_1) on each saved run's latent.
Unified protocol (confirmed 2026-11-23):
  - *_all:    all slice_1 cells; F1 averaged over the true labels of these cells
              (query-only labels count as F1=0 classes - the availability cliff).
  - *_shared: cells whose true label also occurs in slice_0; F1 averaged over the
              shared labels (headline number; isolates integration quality).
Predicted ref-only labels are counted as plain errors, never as extra F1 classes.

Writes per-run metrics.csv + predictions.npz (consumed by 05_plot.py) and the
per-source summary CSV. Decoupled from training so palette/protocol changes
never require re-training.

Usage (tiscope env):
    python 04_evaluate.py --dataset heart_merfish --experiment partial [--source tiscope]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, f1_score, normalized_mutual_info_score,
)
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    get_dataset, get_experiment, sweep_values_for, run_name, RUN_SOURCES, KNN_K,
)


def compute_metrics(y_true, y_pred, labels):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "f1_micro": f1_score(y_true, y_pred, labels=labels, average="micro", zero_division=0),
        "ARI": adjusted_rand_score(y_true, y_pred),
        "NMI": normalized_mutual_info_score(y_true, y_pred),
    }


def evaluate_run(adata, src, meta, log):
    """kNN transfer + unified-protocol metrics for one saved run."""
    label_col, slice_col, ref_slice = meta["label_col"], meta["slice_col"], meta["ref_slice"]
    latent_key = src["latent_key"]

    is_ref = adata.obs[slice_col].astype(str) == ref_slice
    adata.obs[label_col] = adata.obs[label_col].astype("category")
    X_ref = adata[is_ref].obsm[latent_key]
    y_ref = adata[is_ref].obs[label_col].astype(str).values
    X_query = adata[~is_ref].obsm[latent_key]
    y_true = adata[~is_ref].obs[label_col].astype(str).values

    log.info(f"  Fitting kNN (k={KNN_K}, weights=distance) on {X_ref.shape[0]} slice_0 cells...")
    knn = KNeighborsClassifier(n_neighbors=KNN_K, weights="distance")
    knn.fit(X_ref, y_ref)
    y_pred = knn.predict(X_query)

    ref_labels = set(np.unique(y_ref))
    shared = sorted(ref_labels & set(np.unique(y_true)))
    shared_mask = np.isin(y_true, shared)
    all_labels = sorted(set(np.unique(y_true)))
    ref_only_predicted = sorted(set(np.unique(y_pred)) & (ref_labels - set(np.unique(y_true))))

    m_all = compute_metrics(y_true, y_pred, all_labels)
    m_shared = compute_metrics(y_true[shared_mask], y_pred[shared_mask], shared)

    log.info(f"  Shared labels: {len(shared)}/{adata.obs[label_col].nunique()}; "
             f"excluded query cells: {int((~shared_mask).sum())}; "
             f"ref-only labels predicted: {ref_only_predicted}")
    log.info(f"  acc_all={m_all['accuracy']:.4f}, acc_shared={m_shared['accuracy']:.4f}, "
             f"f1_macro_shared={m_shared['f1_macro']:.4f}")

    diag = {
        "n_query": int(len(y_true)),
        "n_shared_cells": int(shared_mask.sum()),
        "K_shared": len(shared),
        "n_ref_only_predicted": len(ref_only_predicted),
        "ref_only_predicted": ";".join(ref_only_predicted),
        "query_only_labels": ";".join(sorted(set(np.unique(y_true)) - ref_labels)),
    }
    return (y_true, y_pred, shared_mask, shared), m_all, m_shared, diag


def main():
    parser = argparse.ArgumentParser(description="Unified evaluation of saved runs")
    parser.add_argument("--dataset", required=True, choices=["sagittal3", "heart_merfish"])
    parser.add_argument("--experiment", required=True, choices=["deformation", "partial"])
    parser.add_argument("--source", default="tiscope", choices=list(RUN_SOURCES),
                        help="Which pipeline's saved latents to evaluate")
    args = parser.parse_args()

    ds_cfg = get_dataset(args.dataset)
    exp_cfg = get_experiment(args.experiment)
    exp_dir = ds_cfg["results_dir"] / args.experiment
    src = RUN_SOURCES[args.source]
    xcol = "noise_scale" if args.experiment == "deformation" else "overlay_ratio"

    log_suffix = "" if args.source == "tiscope" else f"_{args.source}"
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(exp_dir / f"04_evaluate{log_suffix}.log", mode="w")],
    )
    log = logging.getLogger(__name__)
    log.info(f"Dataset: {ds_cfg['name']}, experiment: {args.experiment}, "
             f"source: {args.source}, KNN_K={KNN_K}")

    with open(exp_dir / "preprocess_metadata.json") as f:
        meta = json.load(f)

    all_metrics = []
    for v in sweep_values_for(args.experiment, exp_cfg, args.source):
        name = run_name(args.experiment, v)
        run_path = exp_dir / src["runs_dir"] / name / src["run_adata"]
        if not run_path.exists():
            log.warning(f"Skipping {name}: {run_path} not found")
            continue

        log.info(f"=== {name} ===")
        adata = ad.read_h5ad(run_path)
        out_dir = exp_dir / src["out_root"] / name
        out_dir.mkdir(parents=True, exist_ok=True)

        (y_true, y_pred, shared_mask, shared), m_all, m_shared, diag = evaluate_run(
            adata, src, meta, log)

        row = {xcol: v, "value": v, "run_name": name, "method": args.source}
        row.update(diag)
        row.update({f"{k}_all": val for k, val in m_all.items()})
        row.update({f"{k}_shared": val for k, val in m_shared.items()})
        all_metrics.append(row)
        pd.DataFrame([row]).to_csv(out_dir / "metrics.csv", index=False)

        # Predictions for 05_plot.py; y_true/y_pred ordered as adata[~is_ref]
        np.savez(
            out_dir / "predictions.npz",
            y_true=np.asarray(y_true, dtype=str),
            y_pred=np.asarray(y_pred, dtype=str),
            shared_mask=shared_mask,
            shared_labels=np.array(shared, dtype=str),
        )
        log.info("  Predictions saved")

    summary_path = exp_dir / src["summary_path"]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_metrics).to_csv(summary_path, index=False)
    log.info(f"Summary saved to {summary_path}")
    log.info("Done. Render figures with 05_plot.py.")


if __name__ == "__main__":
    main()
