import argparse
import os
import time

import pandas as pd
import scanpy as sc


def build_parser():
    parser = argparse.ArgumentParser(description="Run Louvain clustering on an AnnData object and save the results.")
    parser.add_argument(
        "--input_anndata",
        type=str,
        required=True,
        help="Path to the input AnnData .h5ad file.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Path to the output .txt file for Louvain clustering results.",
    )
    # parser.add_argument(
    #     "--resolution",
    #     type=float,
    #     default=1.0,
    #     help="Resolution parameter for Louvain clustering (default: 1.0).",
    # )
    return parser


def main():
    sc.settings.verbosity = 3  # Show info messages

    args = build_parser().parse_args()
    outfile = args.output_file
    assert outfile.endswith(".txt"), "Output file must have a .txt extension"
    os.makedirs(os.path.dirname(outfile), exist_ok=True)

    print(f"Reading input anndata from {args.input_anndata}...")
    adata = sc.read_h5ad(args.input_anndata)

    tstart = time.time()
    print("Running Louvain clustering...")
    sc.tl.louvain(adata, key_added="louvain", flavor="igraph", neighbors_key="SPACE")
    elapsed = time.time() - tstart
    print(f"Louvain clustering completed in {elapsed:.2f} seconds.")

    louvain_res = adata.obs[["louvain"]].copy()

    print(f"Writing Louvain clustering results to {outfile}...")
    louvain_res.to_csv(outfile, sep="\t", index=True, header=False)
    print("Done.")


if __name__ == "__main__":
    main()
