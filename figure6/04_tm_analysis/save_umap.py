import argparse
import os

import pandas as pd
import scanpy as sc

def build_parser():
    parser = argparse.ArgumentParser(description="Plot UMAP visualizations for pan-cancer single-cell data")
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Path to the input .h5ad file containing the AnnData object",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save the umap coordinates",
    )
    return parser


def main():
    args = build_parser().parse_args()
    adata = sc.read_h5ad(args.input_file)
    outdir = args.output_dir

    os.makedirs(outdir, exist_ok=True)
    sc.settings.figdir = outdir

    umap = adata.obsm["X_umap"]
    umap_file = os.path.join(outdir, "umap.txt")
    pd.DataFrame(umap, index=adata.obs_names, columns=["UMAP1", "UMAP2"]).to_csv(umap_file, sep="\t", header=False, index=True)
    print(f"UMAP coordinates saved to {umap_file}")


if __name__ == "__main__":
    main()
