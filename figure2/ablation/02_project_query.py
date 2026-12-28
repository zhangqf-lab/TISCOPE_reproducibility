"""Project the published-normalized query X with a variant's trained model.

Usage: tiscope env python -I 02_project_query.py --slug full_model [--gpu 2]
Runs the package TISCOPE_projection (per-slice spatial-graph-only inference on
CPU) and writes results/<slug>/adata_projection.h5ad with obs["projection"]
reference/query labels (2026-10-15).
"""

import argparse
import os
import sys

import scanpy as sc

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TASK_DIR)
import config  # noqa: E402

from tiscope import TISCOPE_projection  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slug", required=True, choices=list(config.VARIANTS))
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    variant = config.VARIANTS[args.slug]
    assert variant["mode"] == "train", f"{args.slug} has no trained model"

    adata_ref = sc.read_h5ad(os.path.join(config.RESULTS_DIR, args.slug, "adata.h5ad"))
    adata_query = sc.read_h5ad(config.QUERY_H5AD)
    print(f"ref {adata_ref.shape} + query {adata_query.shape}")

    TISCOPE_projection(
        adata=adata_query,
        adata_ref=adata_ref,
        k=config.TRAIN_PARAMS["k"],
        seed=config.TRAIN_PARAMS["seed"],
        GPU=args.gpu,
        num_heads=config.TRAIN_PARAMS["num_heads"],
        infer_device=config.TRAIN_PARAMS["infer_device"],
        model_path=os.path.join(config.RESULTS_DIR, args.slug),
        outdir=os.path.join(config.RESULTS_DIR, args.slug),
        outfile="adata_projection.h5ad",
    )


if __name__ == "__main__":
    main()
