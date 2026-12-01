"""Boundary F1: do predicted clusters respect spatial tissue boundaries?

A cell is a ground-truth boundary cell if any spatial KNN neighbour carries a
different `tissue` label, and a predicted boundary cell if any neighbour carries
a different cluster label. Precision / recall / F1 compare the two boundary-cell
sets. Slices are evaluated independently (no edges across slices); counts are
pooled micro-style across slices, with optional per-slice records and macro
average.

Ported from colleague notebook 1_SPACEX_integration/1_AB_bF1.ipynb
(cell-based variant, the notebook's final implementation) 2026-08-24.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import kneighbors_graph


def _get_spatial_coordinates(adata, spatial_key):
    x = adata.obsm[spatial_key]
    if hasattr(x, "toarray"):
        x = x.toarray()
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"obsm['{spatial_key}'] must be a 2D array.")
    return x


def _evaluate_single_group(sub, tissue_key, cluster_key, spatial_key, n_neighbors):
    """Boundary-cell confusion counts for one slice."""
    coords = _get_spatial_coordinates(sub, spatial_key)
    n_cells = sub.n_obs

    empty = {
        "TP": 0,
        "FP": 0,
        "FN": 0,
        "TN": 0,
        "N_Cells_Graph": 0,
        "N_Cells_Evaluated": 0,
    }
    if n_cells < 2:
        return empty

    k = min(int(n_neighbors), n_cells - 1)

    # undirected union KNN graph (i->j or j->i counts once)
    A = kneighbors_graph(coords, n_neighbors=k, mode="connectivity", include_self=False)
    A = A + A.T
    A.data[:] = 1

    rows, cols = A.nonzero()
    if len(rows) == 0:
        return {**empty, "N_Cells_Graph": n_cells}

    # NaN labels factorize to -1; only fully labelled edges are evaluated
    tissue_codes = pd.factorize(sub.obs[tissue_key], sort=False)[0]
    cluster_codes = pd.factorize(sub.obs[cluster_key], sort=False)[0]
    valid_edge = (
        (tissue_codes[rows] != -1)
        & (tissue_codes[cols] != -1)
        & (cluster_codes[rows] != -1)
        & (cluster_codes[cols] != -1)
    )
    rows, cols = rows[valid_edge], cols[valid_edge]

    if len(rows) == 0:
        return {**empty, "N_Cells_Graph": n_cells}

    gt_diff = tissue_codes[rows] != tissue_codes[cols]
    gt_boundary = np.unique(np.concatenate([rows[gt_diff], cols[gt_diff]]))
    pred_diff = cluster_codes[rows] != cluster_codes[cols]
    pred_boundary = np.unique(np.concatenate([rows[pred_diff], cols[pred_diff]]))
    evaluated = np.unique(np.concatenate([rows, cols]))

    is_gt = np.zeros(n_cells, dtype=bool)
    is_gt[gt_boundary] = True
    is_pred = np.zeros(n_cells, dtype=bool)
    is_pred[pred_boundary] = True
    is_eval = np.zeros(n_cells, dtype=bool)
    is_eval[evaluated] = True

    return {
        "TP": int(np.sum(is_gt & is_pred & is_eval)),
        "FP": int(np.sum(~is_gt & is_pred & is_eval)),
        "FN": int(np.sum(is_gt & ~is_pred & is_eval)),
        "TN": int(np.sum(~is_gt & ~is_pred & is_eval)),
        "N_Cells_Graph": n_cells,
        "N_Cells_Evaluated": int(np.sum(is_eval)),
    }


def _summarize_counts(counts, no_boundary_value=np.nan):
    TP, FP, FN = counts["TP"], counts["FP"], counts["FN"]
    n_evaluated = counts.get("N_Cells_Evaluated", 0)
    v = np.nan if no_boundary_value is None else float(no_boundary_value)

    if n_evaluated == 0:
        return {"Boundary_Precision": v, "Boundary_Recall": v, "Boundary_F1": v}
    if TP + FP + FN == 0:  # no boundary and none predicted -> perfect
        return {"Boundary_Precision": 1.0, "Boundary_Recall": 1.0, "Boundary_F1": 1.0}

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "Boundary_Precision": float(precision),
        "Boundary_Recall": float(recall),
        "Boundary_F1": float(f1),
    }


def boundary_f1(
    adata,
    tissue_key,
    cluster_key,
    spatial_key="spatial",
    n_neighbors=20,
    slice_key=None,
    no_boundary_value=np.nan,
    return_per_slice=False,
):
    """Boundary F1 of `cluster_key` against `tissue_key` ground truth.

    Returns a dict with micro Precision/Recall/F1 and pooled confusion counts;
    with return_per_slice=True also a per-slice DataFrame and Macro_* averages.
    """
    for key, store in [(tissue_key, adata.obs), (cluster_key, adata.obs), (slice_key, adata.obs)]:
        if key is not None and key not in store.columns:
            raise KeyError(f"'{key}' not found in adata.obs.columns")
    if spatial_key not in adata.obsm:
        raise KeyError(f"'{spatial_key}' not found in adata.obsm")

    coords_all = _get_spatial_coordinates(adata, spatial_key)
    keep = np.isfinite(coords_all).all(axis=1)
    if slice_key is not None:
        keep &= adata.obs[slice_key].notna().to_numpy()
    adata_graph = adata[keep].copy()

    def run(sub):
        return _evaluate_single_group(
            sub, tissue_key=tissue_key, cluster_key=cluster_key,
            spatial_key=spatial_key, n_neighbors=n_neighbors,
        )

    counts = {k: 0 for k in ["TP", "FP", "FN", "TN", "N_Cells_Graph", "N_Cells_Evaluated"]}
    per_slice_records = []
    if slice_key is None:
        groups = [(None, adata_graph)]
    else:
        groups = [(sl, adata_graph[adata_graph.obs[slice_key] == sl]) for sl in adata_graph.obs[slice_key].unique()]

    for sl, sub in groups:
        c = run(sub)
        for k, v in c.items():
            counts[k] += v
        if slice_key is not None:
            record = {"slice": sl}
            record.update(c)
            record.update(_summarize_counts(c, no_boundary_value))
            per_slice_records.append(record)

    out = {}
    out.update(_summarize_counts(counts, no_boundary_value))
    out.update(counts)
    out["Metric_Averaging"] = "micro" if slice_key is not None else "single_group"

    if return_per_slice and slice_key is not None:
        per_df = pd.DataFrame(per_slice_records)
        out["per_slice"] = per_df
        for m in ["Boundary_Precision", "Boundary_Recall", "Boundary_F1"]:
            vals = per_df[m].to_numpy(dtype=float)
            out[f"Macro_{m}"] = float(np.nanmean(vals)) if np.any(~np.isnan(vals)) else np.nan
    return out
