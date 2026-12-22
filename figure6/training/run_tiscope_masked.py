import argparse
import json
import os

import numpy as np
import scanpy as sc
from tiscope.function import TISCOPE_integration, load_feature_masks

_TEST_SUBSAMPLE = None


def build_args():
    parser = argparse.ArgumentParser(description="Run TISCOPE integration on merged AnnData.")
    parser.add_argument("--input_file", required=True, help="Input merged AnnData file path.")
    parser.add_argument("--output_dir", required=True, help="Output directory for TISCOPE results.")
    parser.add_argument("--batch_size", type=int, default=4096, help="Batch size for training.")
    parser.add_argument("--batch_features_file", type=str, required=True, help="JSON file containing batch-specific features.")
    parser.add_argument("--graph_cache_path", type=str, default=None, help="Path to cache/load the combined graph.")
    return parser


def main():
    args = build_args().parse_args()
    input_file = args.input_file
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    adata = sc.read_h5ad(input_file)
    batch_features = json.load(open(args.batch_features_file, "r"))
    batch_masks = load_feature_masks(batch_features, adata.var_names)

    if _TEST_SUBSAMPLE is not None:
        dsets = adata.obs["dataset"].unique().tolist()
        chosen_dsets = np.random.choice(dsets, size=int(len(dsets) * _TEST_SUBSAMPLE), replace=False).tolist()
        adata = adata[adata.obs["dataset"].isin(chosen_dsets)].copy()
        print(f"Subsampled to {adata.n_obs} cells from datasets: {chosen_dsets}")

    TISCOPE_integration(
        adata,
        batch_masks=batch_masks,
        outdir=output_dir,
        graph_cache_path=args.graph_cache_path,
        slice_name="dataset",
        batch_name="dataset",
        batch_size=args.batch_size,
        # do_compute_umap=False,
    )


if __name__ == "__main__":
    main()
