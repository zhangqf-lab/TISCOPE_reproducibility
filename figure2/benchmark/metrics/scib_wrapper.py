"""Single-run integration metrics. Use saved clusters for the main benchmark.
The ablation workflow can request a new clustering. See score_runs.py for scaling."""

import argparse
import random
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation
from sklearn.metrics.cluster import adjusted_rand_score as ARI
from sklearn.metrics.cluster import normalized_mutual_info_score as NMI

from tiscope_utils import getNClusters, overcorrection_score

warnings.filterwarnings("ignore")

# final table layout: column -> metric group (tLISI naming; OPS = 1 - OC as
# its own group, 2026-08-24)
METRIC_ORDER = [
    "Isolated labels", "NMI", "ARI", "Silhouette label", "tLISI",
    "Silhouette batch", "iLISI", "KBET", "Graph connectivity", "OPS",
]
METRIC_TYPE = (["Bio conservation"] * 5) + (["Batch correction"] * 4) + [
    "Over-correction prevention"
]
TOTAL_WEIGHTS = {
    "Bio conservation": 0.6,
    "Batch correction": 0.3,
    "Over-correction prevention": 0.1,
}
LABEL_KEY = "label"     # internal obs column for the bio labels
BATCH_KEY = "batch"     # internal obs column for the batch labels
CLUSTER_KEY = "cluster"  # obs column written by getNClusters


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rapids_available() -> bool:
    try:
        import rapids_singlecell  # noqa: F401

        return True
    except ImportError:
        return False


def compute_integration_metrics(
    emb,
    labels,
    batch,
    method="embedding",
    n_clusters=None,
    cluster_method="leiden",
    seed=42,
    n_jobs=12,
    use_rapids=None,
    neighbors_n=15,
    oc_n_neighbors=100,
    return_clustering=False,
    saved_clusters=None,
) -> pd.DataFrame:
    """scib + TISCOPE-protocol integration metrics for one embedding.

    Args:
        emb: (n_cells, d) array-like embedding.
        labels: (n_cells,) bio labels (ground truth).
        batch: (n_cells,) batch labels.
        method: name used for this embedding in the result table.
        n_clusters: clustering target count (default: #unique labels).
        cluster_method: "leiden" or "louvain" (tiscope.utils.getNClusters).
        seed: seed for clustering / torch.
        n_jobs: Benchmarker workers.
        use_rapids: run clustering via rapids_singlecell (default: auto).
        neighbors_n: scanpy neighbor count for the clustering graph.
        oc_n_neighbors: neighbors for overcorrection_score.
        return_clustering: return (df, per-cell cluster list, converged
            resolution) so callers persist the exact clustering behind ARI/NMI
            instead of re-running it (2026-10-22).

    Returns:
        DataFrame matching the study table layout: one row `method` plus
        a "Metric Type" row; columns = METRIC_ORDER + aggregate scores
        (Total = 0.6 * Bio conservation + 0.3 * Batch correction
        + 0.1 * Over-correction prevention, on raw values).
    """
    emb = np.asarray(emb, dtype=np.float32)
    labels = pd.Series(labels).astype(str).reset_index(drop=True)
    batch = pd.Series(batch).astype(str).reset_index(drop=True)
    if not (len(labels) == len(batch) == emb.shape[0]):
        raise ValueError("emb, labels and batch must have the same length")
    if labels.isna().any() or batch.isna().any():
        raise ValueError("labels and batch must not contain NA")
    if use_rapids is None:
        use_rapids = rapids_available()

    seed_everything(seed)
    if n_clusters is None:
        n_clusters = labels.nunique()

    adata = AnnData(
        X=emb.copy(),
        obs=pd.DataFrame({LABEL_KEY: labels.values, BATCH_KEY: batch.values}),
    )
    adata.obs_names = [f"cell_{i}" for i in range(emb.shape[0])]
    adata.var_names = [f"dim_{i}" for i in range(emb.shape[1])]
    adata.obsm[method] = emb.copy()

    if saved_clusters is None:
        # cluster into the ground-truth cluster count, then ARI/NMI against labels
        sc.pp.neighbors(adata, n_neighbors=neighbors_n, use_rep=method,
                        random_state=seed)
        resolution = getNClusters(
            adata, n_cluster=n_clusters, method=cluster_method,
            random_state=seed, key_added=CLUSTER_KEY, use_rapids=use_rapids,
        )
        clusters = adata.obs[CLUSTER_KEY].astype(str).tolist()
        print(
            f"{cluster_method}: {adata.obs[CLUSTER_KEY].nunique()} clusters "
            f"at resolution {resolution:.6g} (target {n_clusters})"
        )

    else:
        clusters = np.asarray(saved_clusters).astype(str).tolist()
        if len(clusters) != len(labels):
            raise ValueError("Expected one saved cluster label per cell")
        adata.obs[CLUSTER_KEY] = pd.Categorical(clusters)
        resolution = None

    # scib metrics on the embedding
    bm = Benchmarker(
        adata,
        batch_key=BATCH_KEY,
        label_key=LABEL_KEY,
        embedding_obsm_keys=[method],
        n_jobs=n_jobs,
        bio_conservation_metrics=BioConservation(
            nmi_ari_cluster_labels_kmeans=False,
        ),
        batch_correction_metrics=BatchCorrection(
            pcr_comparison=False,
        ),
    )
    bm.benchmark()
    df = bm.get_results(min_max_scale=False)
    df.drop(
        ["Total", "Batch correction", "Bio conservation"],
        axis=1, inplace=True, errors="ignore",
    )
    df.rename(columns={"cLISI": "tLISI"}, inplace=True)

    # non-scib metrics; OPS = 1 - overcorrection, its own metric group (2026-08-24)
    df.loc[method, "ARI"] = ARI(labels.tolist(), clusters)
    df.loc[method, "NMI"] = NMI(labels.tolist(), clusters)
    oc = overcorrection_score(emb, labels, n_neighbors=oc_n_neighbors)
    df.loc[method, "OPS"] = 1.0 - oc
    df.loc["Metric Type", list(df.columns)] = [
        METRIC_TYPE[METRIC_ORDER.index(c)] if c in METRIC_ORDER else None
        for c in df.columns
    ]
    df = df[METRIC_ORDER]

    per_class_score = (
        df.transpose()
        .groupby("Metric Type")
        .apply(lambda d: d[method].astype(float).mean())
    )
    per_class_score["Total"] = sum(
        per_class_score[k] * w for k, w in TOTAL_WEIGHTS.items()
    )
    per_class_score.name = method
    df = pd.concat([df, per_class_score.to_frame().T], axis=1)
    df.loc["Metric Type", per_class_score.index] = "Aggregate score"
    if return_clustering:
        return df, clusters, resolution
    return df


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--h5ad", required=True, help="h5ad holding the embedding")
    ap.add_argument("--emb-key", required=True, help="obsm key of the embedding")
    ap.add_argument("--label-col", required=True, help="obs column of bio labels")
    ap.add_argument("--batch-col", required=True, help="obs column of batch labels")
    ap.add_argument("--method", default=None,
                    help="method name (default: emb-key)")
    ap.add_argument("--cluster-col", default="cluster", help="Saved cluster labels in obs")
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True, help="output csv path")
    args = ap.parse_args()

    adata = sc.read_h5ad(args.h5ad)
    if args.emb_key not in adata.obsm:
        raise KeyError(f"{args.emb_key} not in adata.obsm of {args.h5ad}")
    method = args.method if args.method else args.emb_key

    df = compute_integration_metrics(
        adata.obsm[args.emb_key],
        adata.obs[args.label_col],
        adata.obs[args.batch_col],
        method=method,
        saved_clusters=adata.obs[args.cluster_col].to_numpy(),
        seed=args.seed,
        n_jobs=args.n_jobs,
        use_rapids=False,
    )
    df.to_csv(args.out)
    print(f"Metrics saved to {args.out}")


if __name__ == "__main__":
    main()
