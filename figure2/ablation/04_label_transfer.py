"""Evaluate distance-weighted label transfer on AB with 20 nearest reference cells."""

import argparse
import os
import sys

import pandas as pd
import scanpy as sc

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TASK_DIR)
import config  # noqa: E402

sys.path.insert(0, os.path.join(TASK_DIR, "../../figure3/common_projection_evaluation"))
from label_transfer import label_transfer_metrics  # noqa: E402

LABEL_COL = "tissue"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slugs", nargs="+", default=list(config.VARIANTS))
    args = ap.parse_args()

    rows = []
    for slug in args.slugs:
        adata = sc.read_h5ad(config.PROJ_H5AD[slug])
        res = label_transfer_metrics(
            adata,
            latent_key=config.EMB_KEY[slug],
            label_key=LABEL_COL,
            mapping_entity_key="projection",
            n_neighbors=20,
            weights="distance",
            n_jobs=-1,
        )
        del adata
        rows.append({"slug": slug} | res["metrics"])
        print(slug, res["metrics"])

    out = pd.DataFrame(rows).set_index("slug")
    if set(args.slugs) == set(config.VARIANTS) and out.index.is_unique:
        out.to_csv(os.path.join(config.RESULTS_DIR, "label_transfer_metrics.csv"))
        selected = out.loc[list(config.COMPARISON)].rename(index=config.COMPARISON)
        selected.to_csv(os.path.join(config.RESULTS_DIR, "transfer.csv"))
    print(out.to_string())


if __name__ == "__main__":
    main()
