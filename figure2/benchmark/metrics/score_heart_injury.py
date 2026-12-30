"""Score heart injury separately from the five-dataset integration benchmark."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[3] / "data" / "figure2" / "injury" / "metrics_all.csv"
METRIC_ORDER = ["Silhouette batch", "iLISI", "KBET", "Graph connectivity", "OPS"]
LABEL_KEY = "label"
BATCH_KEY = "batch"


def compute_batch_metrics(emb, umap, labels, batch, method, n_jobs=12, oc_n_neighbors=100):
    """Batch-correction scib metrics + OPS for one embedding (one table row).

    scib metrics run on the latent embedding `emb`; OPS on the 2-D UMAP
    coordinates `umap`.
    """
    from anndata import AnnData
    from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation
    from tiscope_utils import overcorrection_score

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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived", action="store_true", help="Summarize the supplied metric table")
    parser.add_argument("--methods", nargs="+", help="Method IDs for a new evaluation")
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    if args.archived:
        if args.methods:
            parser.error("--methods applies only to new runs")
        table = pd.read_csv(ARCHIVE, index_col=0)[METRIC_ORDER].astype(float)
        out = HERE / "results" / "heart_injury_archived"
    else:
        from score_runs import BASELINES, SPATIAL, load

        methods = SPATIAL + list(BASELINES)
        if args.methods and not set(args.methods).issubset(methods):
            parser.error(f"Choose methods from {methods}")
        rows = []
        for method in args.methods or methods:
            z, obs, xy = load(method, "Liulab_heart")
            rows.append(compute_batch_metrics(z, xy, obs["gt"], obs["batch"], method, args.jobs))
        table = pd.concat(rows, verify_integrity=True)
        out = HERE / "results" / "heart_injury"

    out.mkdir(parents=True, exist_ok=True)
    table.index.name = "Method"
    batch = table[METRIC_ORDER[:4]]
    table["Batch correction"] = batch.mean(axis=1, skipna=False)
    table["Total"] = 0.75 * table["Batch correction"] + 0.25 * table["OPS"]
    table.to_csv(out / "metrics.csv")
    # Scale only complete rows across methods, keeping OPS on its own scale.
    complete = batch.dropna()
    if len(complete) >= 2:
        scaled = pd.DataFrame(MinMaxScaler().fit_transform(complete),
                              columns=complete.columns, index=complete.index)
        scaled["Batch correction"] = scaled.mean(axis=1)
        scaled.to_csv(out / "batch_scaled.csv")
    print(f"Wrote heart injury results to {out}")


if __name__ == "__main__":
    main()
