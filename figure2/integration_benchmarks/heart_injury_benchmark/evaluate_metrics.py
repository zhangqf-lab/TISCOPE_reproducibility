"""Batch-correction-only scib metrics + TISCOPE OPS for the heart injury benchmark.

Task spec (2026-09-03): batch correction only, no bio conservation — all 617
injure cells sit in Batch 1, so the structure/condition labels are
batch-confounded and bio conservation metrics would be misleading. Adapted
from tasks/common_integration_evaluation/scib_wrapper.py: BioConservation
fully disabled and the bisection clustering dropped (it only fed bio
ARI/NMI); OPS = 1 - overcorrection_score from the common task's
tiscope_utils, computed on the UMAP coordinates following the rebuttal
precedent experiments/heart_injury_rawcounts/calc_ops_heart.py (scib metrics
stay on the latent embedding, as in the original benchmark get_metrics.py).
Aggregates: Batch correction = mean of its 4 metrics,
Total = 0.75 * Batch correction + 0.25 * OPS (the wrapper's 0.3/0.1 weights
renormalized). Run with the rapids env (scib_metrics only exists there).
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "common_integration_evaluation",
    ),
)
from tiscope_utils import overcorrection_score

TASK_DIR = os.path.dirname(os.path.abspath(__file__))

# final table layout: column -> metric group (OPS = 1 - OC as its own group)
METRIC_ORDER = ["Silhouette batch", "iLISI", "KBET", "Graph connectivity", "OPS"]
METRIC_TYPE = (["Batch correction"] * 4) + ["Over-correction prevention"]
LABEL_KEY = "label"
BATCH_KEY = "batch"

METHODS = {
    "BANKSY": (os.path.join(TASK_DIR, "results/BANKSY/adata.h5ad"), "BANKSY_latent_harmony"),
    "CellCharter": (os.path.join(TASK_DIR, "results/CellCharter/adata.h5ad"), "CellCharter_latent"),
    "STAligner": (os.path.join(TASK_DIR, "results/STAligner/adata.h5ad"), "STAligner_latent"),
    # precomputed v3 embeddings supplied in task.md (2026-09-03)
    "CAST": ("/data1/liyuzhe/SPACEX_results/benchmark/adata_CAST_Liulab_heart_emb_v3.h5ad", "CAST_embedding"),
    "SPACE": ("/data1/liyuzhe/SPACEX_results/model/Liulab_heart_SPACE_v3/adata.h5ad", "latent"),
    # NicheCompass swapped to the retrained v32 model, 271-d latent (2026-09-09)
    "NicheCompass": ("/data1/liyuzhe/SPACEX_results/benchmark/nichecompass/Liulab_heart_v32/sample_integration/09092026_204219/model/adata.h5ad", "nichecompass_latent"),
    "TISCOPE": ("/data1/liyuzhe/SPACEX_results/model/Liulab_heart_v3/adata.h5ad", "latent"),
}


def compute_batch_metrics(emb, umap, labels, batch, method, n_jobs=12, oc_n_neighbors=100):
    """Batch-correction scib metrics + OPS for one embedding (one table row).

    scib metrics run on the latent embedding `emb`; OPS on the 2-D UMAP
    coordinates `umap` (rebuttal convention, calc_ops_heart.py).
    """
    emb = np.asarray(emb, dtype=np.float32)
    labels = pd.Series(labels).astype(str).values
    batch = pd.Series(batch).astype(str).values

    adata = AnnData(
        X=emb.copy(),
        obs=pd.DataFrame({LABEL_KEY: labels, BATCH_KEY: batch}),
    )
    adata.obs_names = [f"cell_{i}" for i in range(emb.shape[0])]
    adata.var_names = [f"dim_{i}" for i in range(emb.shape[1])]
    adata.obsm[method] = emb.copy()

    bm = Benchmarker(
        adata,
        batch_key=BATCH_KEY,
        label_key=LABEL_KEY,
        embedding_obsm_keys=[method],
        n_jobs=n_jobs,
        bio_conservation_metrics=BioConservation(
            isolated_labels=False,
            nmi_ari_cluster_labels_kmeans=False,
            nmi_ari_cluster_labels_leiden=False,
            silhouette_label=False,
            clisi_knn=False,
        ),
        batch_correction_metrics=BatchCorrection(
            pcr_comparison=False,
        ),
    )
    bm.benchmark()
    # get_results() hardcodes a Bio-conservation Total and crashes when all
    # bio metrics are off, so read raw results and clean names ourselves
    # (mapping from scib_metrics.benchmark._core.metric_name_cleaner)
    res = bm._results.loc[bm._results.index != "Metric Type", method]
    clean = {
        "silhouette_batch": "Silhouette batch",
        "ilisi_knn": "iLISI",
        "kbet_per_label": "KBET",
        "graph_connectivity": "Graph connectivity",
    }
    df = pd.DataFrame(
        [[res[raw] for raw in clean]], index=[method], columns=list(clean.values())
    )

    # OPS = 1 - overcorrection on the UMAP coordinates, its own metric group
    oc = overcorrection_score(umap, labels, n_neighbors=oc_n_neighbors)
    df.loc[method, "OPS"] = 1.0 - oc
    df = df[METRIC_ORDER]
    print(f"{method}: " + ", ".join(f"{c}={df.loc[method, c]:.4f}" for c in METRIC_ORDER))
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default=os.path.join(TASK_DIR, "results"))
    ap.add_argument("--out", default=os.path.join(TASK_DIR, "results/metrics_batch_only.csv"))
    ap.add_argument("--methods", nargs="+", default=list(METHODS),
                    help="subset of methods to evaluate (default: all)")
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--oc-n-neighbors", type=int, default=100)
    args = ap.parse_args()

    rows = []
    for method in args.methods:
        h5ad, emb_key = METHODS[method]
        adata = sc.read_h5ad(h5ad, backed="r")
        # combined label: structure + condition (task.md; 3 classes, Atrial_injure empty)
        labels = (
            adata.obs["structure"].astype(str) + "_" + adata.obs["condition"].astype(str)
        ).values
        batch = adata.obs["batch"].astype(str).values
        emb = np.asarray(adata.obsm[emb_key], dtype=np.float32)
        umap = np.asarray(adata.obsm["X_umap"], dtype=np.float32)
        adata.file.close()
        rows.append(
            compute_batch_metrics(
                emb, umap, labels, batch, method,
                n_jobs=args.n_jobs, oc_n_neighbors=args.oc_n_neighbors,
            )
        )
        del emb, umap

    out = pd.concat(rows)
    # aggregates: Batch correction = mean of its 4 metrics; Total = 0.75 * BC
    # + 0.25 * OPS (renormalized weights)
    out["Batch correction"] = out[METRIC_ORDER[:4]].astype(float).mean(axis=1)
    out["Total"] = 0.75 * out["Batch correction"] + 0.25 * out["OPS"]
    out.to_csv(args.out)
    print(f"Metrics saved to {args.out}")
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
