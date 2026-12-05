"""Adapt the colleague's integration-benchmark results to this task's format.

Source: /data3/casual/zengxudong/project/tiscope/integration_benchmark/
integration_benchmark_results/{method}/{method[_variant]}.Liulab_heart.* —
5 extra methods (scgpt, scalex, pca, scarches, nicheformer). Cell-wise objects
are ordered exactly like /data2/liyuzhe/data/SPACEX/adata_Liulab_heart_raw.h5ad,
whose obs_names equal our refined input cell-for-cell (verified 2026-09-03),
so arrays align by position.

Per variant (robust to missing files — unfinished runs are skipped with a
log line and join on the next run once their files appear):
- {p}.umap.npy       -> results/new_methods/<name>/adata.h5ad
                        (lightweight: obs from the refined data + X_umap),
                        consumed by plot_umaps.py
- {p}.metrics.csv    -> the 4 batch-correction columns only; the Over
                        correction column is ignored (legacy protocol,
                        per user 2026-09-03)
- {p}.ops.pkl        -> stored as ops_colleague (reference; different scale
                        from ours)
- OPS (ours)         -> 1 - overcorrection_score on the variant's UMAP with
                        structure_condition labels, n_neighbors=100 — same
                        protocol as the 7 existing methods

Outputs results/new_methods/metrics_new_methods.csv (rows = variants, missing
metrics NaN, Batch correction/Total only when all 4 batch metrics exist) and
results/metrics_all.csv (the 7 existing + new methods; feeds the batch table
plot). Run with the tiscope env.
"""

import os
import pickle
import sys

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "common_integration_evaluation",
    ),
)
from tiscope_utils import overcorrection_score

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
NEW_RESULTS = "/data3/casual/zengxudong/project/tiscope/integration_benchmark/integration_benchmark_results"
REFINED = os.path.join(TASK_DIR, "data/adata_Liulab_heart_refined.h5ad")

# display name -> (method subdir, file prefix); nicheformer_finetune included
# so it joins automatically once the colleague's run finishes
VARIANTS = [
    ("scgpt_zeroshot", "scgpt", "scgpt_zeroshot"),
    ("scgpt_finetune", "scgpt", "scgpt_finetune"),
    ("scalex", "scalex", "scalex"),
    ("pca", "pca", "pca"),
    ("scarches", "scarches", "scarches"),
    ("nicheformer_zeroshot", "nicheformer", "nicheformer_zeroshot"),
    ("nicheformer_finetune", "nicheformer", "nicheformer_finetune"),
]

BATCH_COLS = ["Silhouette batch", "iLISI", "KBET", "Graph connectivity"]
OUT_COLS = BATCH_COLS + ["OPS", "ops_colleague", "Batch correction", "Total"]
LEGACY_CSV = os.path.join(TASK_DIR, "results/metrics_batch_only.csv")


def load_obs():
    """obs of the refined input (structure/condition/batch for coloring)."""
    ad = sc.read_h5ad(REFINED, backed="r")
    obs = ad.obs[["batch", "structure", "condition"]].copy()
    ad.file.close()
    return obs


def adapt(name, method_dir, prefix, obs):
    """Adapt one variant; returns its metric row (or None if no umap yet)."""
    base = os.path.join(NEW_RESULTS, method_dir, f"{prefix}.Liulab_heart")
    umap_file = f"{base}.umap.npy"
    if not os.path.exists(umap_file):
        print(f"[skip] {name}: no {os.path.basename(umap_file)} yet")
        return None
    umap = np.load(umap_file)
    assert umap.shape == (obs.shape[0], 2), f"{name}: umap shape {umap.shape}"

    outdir = os.path.join(TASK_DIR, "results/new_methods", name)
    os.makedirs(outdir, exist_ok=True)
    AnnData(obs=obs.copy(), obsm={"X_umap": umap.astype(np.float32)}).write_h5ad(
        os.path.join(outdir, "adata.h5ad")
    )

    row = {c: np.nan for c in OUT_COLS}

    metrics_file = f"{base}.metrics.csv"
    if os.path.exists(metrics_file):
        df = pd.read_csv(metrics_file, index_col=0)
        vals = df.loc[prefix] if prefix in df.index else df.iloc[0]
        for c in BATCH_COLS:
            row[c] = float(vals[c])
    else:
        print(f"[info] {name}: metrics.csv not finished yet")

    ops_file = f"{base}.ops.pkl"
    if os.path.exists(ops_file):
        ops = pickle.load(open(ops_file, "rb"))
        v = ops.get(prefix, next(iter(ops.values())))
        row["ops_colleague"] = float(v)

    # our OPS protocol: 1 - overcorrection_score on the UMAP coords
    labels = (obs["structure"].astype(str) + "_" + obs["condition"].astype(str)).values
    row["OPS"] = 1.0 - overcorrection_score(umap.astype(np.float32), labels, n_neighbors=100)

    if not np.isnan([row[c] for c in BATCH_COLS]).any():
        row["Batch correction"] = float(np.mean([row[c] for c in BATCH_COLS]))
        row["Total"] = 0.75 * row["Batch correction"] + 0.25 * row["OPS"]
    return pd.Series(row, name=name)


def main():
    obs = load_obs()
    rows = []
    for name, method_dir, prefix in VARIANTS:
        row = adapt(name, method_dir, prefix, obs)
        if row is not None:
            rows.append(row)
            print(
                f"[ok] {name}: OPS={row['OPS']:.4f}"
                + (f" ops_colleague={row['ops_colleague']:.4f}" if not np.isnan(row["ops_colleague"]) else "")
                + (f" Total={row['Total']:.4f}" if not np.isnan(row["Total"]) else " (metrics pending)")
            )
    new = pd.DataFrame(rows)[OUT_COLS]
    outdir = os.path.join(TASK_DIR, "results/new_methods")
    os.makedirs(outdir, exist_ok=True)
    new.round(4).to_csv(os.path.join(outdir, "metrics_new_methods.csv"))

    legacy = pd.read_csv(LEGACY_CSV, index_col=0)
    legacy["ops_colleague"] = np.nan
    combined = pd.concat([legacy, new])
    combined.round(4).to_csv(os.path.join(TASK_DIR, "results/metrics_all.csv"))
    print(f"saved results/new_methods/metrics_new_methods.csv and results/metrics_all.csv")


if __name__ == "__main__":
    main()
