"""Compute unscaled integration metrics for the three AB DNG variants."""
from pathlib import Path
import sys

import pandas as pd
import scanpy as sc
import config

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "benchmark" / "metrics"))
from scib_wrapper import compute_integration_metrics


def main():
    results = Path(config.RESULTS_DIR)
    rows = []
    for slug, label in config.COMPARISON.items():
        folder = results / slug
        ref = sc.read_h5ad(folder / "adata.h5ad")
        metrics, clusters, resolution = compute_integration_metrics(
            ref.obsm[config.EMB_KEY[slug]], ref.obs["tissue"], ref.obs["batch"],
            method=label, cluster_method="louvain", return_clustering=True,
            use_rapids=False,
        )
        rows.append(metrics.loc[label])
        pd.DataFrame({"cell": ref.obs_names, "cluster": clusters,
                      "resolution": resolution}).to_csv(folder / "integration_clusters.csv", index=False)
        del ref

    scores = pd.DataFrame(rows).astype(float)
    scores.index.name = "Method"
    scores.to_csv(results / "integration_raw.csv")
    groups = ["Bio conservation", "Batch correction", "Over-correction prevention", "Total"]
    scores[groups].to_csv(results / "integration.csv")


if __name__ == "__main__":
    main()
