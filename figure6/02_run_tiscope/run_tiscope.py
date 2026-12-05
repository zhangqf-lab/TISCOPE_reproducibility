import argparse
import os

import scanpy as sc
from tiscope.function import TISCOPE_integration


def build_args():
    parser = argparse.ArgumentParser(description="Run TISCOPE integration on merged AnnData.")
    parser.add_argument("--input_file", required=True, help="Input merged AnnData file path.")
    parser.add_argument("--output_dir", required=True, help="Output directory for TISCOPE results.")
    parser.add_argument("--batch_size", type=int, default=4096, help="Batch size for training.")
    return parser


def main():
    args = build_args().parse_args()
    input_file = args.input_file
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    adata = sc.read_h5ad(input_file)
    TISCOPE_integration(
        adata,
        outdir=output_dir,
        slice_name="dataset",
        batch_name="dataset",
        batch_size=args.batch_size,
        # do_compute_umap=False,
    )


if __name__ == "__main__":
    main()
