import argparse
import os
import time

import pandas as pd
import scanpy as sc


def build_parser():
    parser = argparse.ArgumentParser(description="Run Leiden clustering on an AnnData object and save the results.")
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
        help="Path to the output .txt file for Leiden clustering results.",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=1.0,
        help="Resolution parameter for Leiden clustering (default: 1.0).",
    )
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
    print("Running Leiden clustering...")
    sc.tl.leiden(adata, resolution=args.resolution, key_added="leiden", flavor="igraph", neighbors_key="SPACE")
    elapsed = time.time() - tstart
    print(f"Leiden clustering completed in {elapsed:.2f} seconds.")

    leiden_res = adata.obs[["leiden"]].copy()

    print(f"Writing Leiden clustering results to {outfile}...")
    leiden_res.to_csv(outfile, sep="\t", index=True, header=False)
    print("Done.")


if __name__ == "__main__":
    main()
