import argparse
import os

import pandas as pd
import scanpy as sc


def build_argparser():
    parser = argparse.ArgumentParser(description="Create an AnnData shell object.")
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Path to the input anndata file.",
    )
    parser.add_argument(
        "--leiden_files",
        type=str,
        nargs="+",
        help="List of paths to leiden clustering result files.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Path to save the AnnData shell object.",
    )
    return parser


def main():
    parser = build_argparser()
    args = parser.parse_args()

    # Load the original AnnData object
    print(f"Loading AnnData from {args.input_file}...")
    adata = sc.read_h5ad(args.input_file)

    # load leiden clustering results and add to adata.obs
    if args.leiden_files:
        for leiden_file in args.leiden_files:
            print(f"Loading leiden clustering from {leiden_file}...")
            leiden_data = pd.read_csv(leiden_file, sep="\t", index_col=0, header=None, names=["leiden"])

            leiden_col_name = os.path.splitext(os.path.basename(leiden_file))[0]
            adata.obs[leiden_col_name] = leiden_data.loc[adata.obs_names, "leiden"].values

    # remove X, raw, layers
    adata.X = None
    adata.raw = None
    adata.layers = {}
    print("Removed X, raw, and layers from AnnData.")

    # Save the modified AnnData object
    print(f"Saving modified AnnData to {args.output_file}...")
    adata.write_h5ad(args.output_file)
    print("Done.")


if __name__ == "__main__":
    main()
