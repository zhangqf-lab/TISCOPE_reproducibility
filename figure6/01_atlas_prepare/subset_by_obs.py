import argparse
import os

import scanpy as sc


def build_parser():
    parser = argparse.ArgumentParser(description="Subset anndata by a list of obs names.")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input .h5ad file.")
    parser.add_argument("--obs_file", type=str, required=True, help="Path to the output .txt file for obs list.")
    parser.add_argument("--output_file", type=str, required=True, help="Path to the output .h5ad file.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    input_file = args.input_file
    obs_file = args.obs_file
    output_file = args.output_file

    print(f"Loading data from {input_file}...")
    adata = sc.read_h5ad(input_file)

    print(f"Reading obs names from {obs_file}...")
    obs_names = open(obs_file).read().splitlines()

    print(f"Subsetting data to {len(obs_names)} obs...")
    adata_subset = adata[obs_names].copy()

    output_dir = os.path.dirname(output_file)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Writing subsetted data to {output_file}...")
    adata_subset.write_h5ad(output_file)
    print("Done.")


if __name__ == "__main__":
    main()
