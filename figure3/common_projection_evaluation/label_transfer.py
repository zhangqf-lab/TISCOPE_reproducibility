"""Shared label-transfer (projection) evaluation helpers.

Migrated from ../projection_metrics_ablation/label_transfer_metrics.py and
../projection_comparison/plot_AB_projection_multiseed.py (2026-08-24): the
KNN(n_neighbors) reference->query transfer in any embedding with its metric
set — accuracy, weighted/macro/micro F1, ARI, NMI — plus the row-normalized
confusion matrix, and the on-disk caches that let plotting reruns skip label
transfer entirely. Works on any triple (obsm[latent_key], obs[label_key],
obs[mapping_entity_key]) where mapping_entity_key marks each cell as
reference or query; per-label loops, file writing and plotting live in the
callers.
"""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    normalized_mutual_info_score,
)
from sklearn.neighbors import KNeighborsClassifier


def label_transfer_metrics(
    adata,
    latent_key,
    label_key,
    mapping_entity_key,
    ref_label="reference",
    query_label="query",
    n_neighbors=20,
    n_jobs=1,
    weights="uniform",
):
    """Train a KNN classifier on reference cells, predict query cell labels.

    weights passes through to sklearn so distance-weighted KNN (the
    projection_comparison/04_evaluate.py convention) can reuse this; the
    default keeps the projection_metrics_ablation numbers unchanged.

    Returns a dict with:
      metrics:  {"acc", "f1_weighted", "f1_macro", "f1_micro", "ari", "nmi"}
      labels:   sorted union of true and predicted query labels (cm axis order)
      confusion: row-normalized confusion matrix (rows = true, cols = predicted)
      n_ref / n_query: cell counts on each side
    """
    entity = adata.obs[mapping_entity_key].astype(str).values
    is_ref = entity == ref_label
    is_query = entity == query_label
    if not is_ref.any() or not is_query.any():
        raise ValueError(
            f"mapping_entity_key {mapping_entity_key!r} must contain both "
            f"{ref_label!r} ({is_ref.sum()}) and {query_label!r} "
            f"({is_query.sum()}) cells"
        )

    X = adata.obsm[latent_key]
    y = adata.obs[label_key].values
    clf = KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights,
                               n_jobs=n_jobs)
    clf.fit(X[is_ref], y[is_ref])
    y_true = y[is_query]
    y_pred = clf.predict(X[is_query])

    labels = sorted(set(y_true) | set(y_pred))
    return {
        "metrics": {
            "acc": accuracy_score(y_true, y_pred),
            "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
            "f1_macro": f1_score(y_true, y_pred, average="macro"),
            "f1_micro": f1_score(y_true, y_pred, average="micro"),
            "ari": adjusted_rand_score(y_true, y_pred),
            "nmi": normalized_mutual_info_score(y_true, y_pred),
        },
        "labels": labels,
        "confusion": confusion_matrix(y_true, y_pred, labels=labels, normalize="true"),
        "n_ref": int(is_ref.sum()),
        "n_query": int(is_query.sum()),
    }


def load_metrics_csv(path, expected_rows, required_cols):
    """Return the saved metrics table if it has every expected row and metric
    column, else None so the caller recalculates."""
    if not os.path.exists(path):
        return None

    metrics = pd.read_csv(path, index_col=0)

    missing_rows = set(expected_rows) - set(metrics.index)
    missing_cols = set(required_cols) - set(metrics.columns)
    if missing_rows or missing_cols:
        print(
            f"Existing metrics CSV is incomplete; recalculating.\n"
            f"  missing rows: {sorted(missing_rows)}\n"
            f"  missing columns: {sorted(missing_cols)}"
        )
        return None

    metrics = metrics.loc[expected_rows]
    print(f"Loaded existing metrics: {path}")
    print("Skipping metric recalculation.")
    return metrics


def load_confusion_cache(path, keys):
    """Load {key: {"confusion", "labels"}} for the keys present in an npz
    written by save_confusion_cache; unreadable file -> partial/empty dict."""
    if not os.path.exists(path):
        return {}

    cache = {}
    try:
        with np.load(path, allow_pickle=False) as data:
            for key in keys:
                cm_key = f"{key}_confusion"
                labels_key = f"{key}_labels"
                if cm_key not in data or labels_key not in data:
                    continue
                cache[key] = {
                    "confusion": data[cm_key],
                    "labels": data[labels_key].astype(str).tolist(),
                }
    except Exception as exc:
        print(
            f"Could not read transfer cache ({exc}); "
            "missing confusion matrices will be recomputed."
        )
    return cache


def save_confusion_cache(path, cache):
    """Save a {key: {"confusion", "labels"}} dict as one compressed npz."""
    payload = {}
    for key, result in cache.items():
        payload[f"{key}_confusion"] = np.asarray(result["confusion"], dtype=float)
        payload[f"{key}_labels"] = np.asarray(result["labels"], dtype=str)
    if payload:
        np.savez_compressed(path, **payload)
        print(f"Saved transfer cache: {path}")
