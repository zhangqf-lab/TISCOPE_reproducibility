import argparse
import os

import scanpy as sc
from tiscope.function import TISCOPE_projection


def build_args():
    parser = argparse.ArgumentParser(description="Run TISCOPE projection on merged AnnData.")
    parser.add_argument("--model_dir", required=True, help="Directory containing TISCOPE model files.")
    parser.add_argument("--ref_file", required=True, help="Input merged AnnData file path.")
    parser.add_argument("--batch_key", default="dataset", help="Batch key for TISCOPE projection.")
    parser.add_argument("--query_file", required=True, help="Input merged AnnData file path.")
    parser.add_argument("--output_dir", required=True, help="Output directory for TISCOPE results.")
    return parser


def main():
    args = build_args().parse_args()
    model_path = args.model_dir
    ref_file = args.ref_file
    query_file = args.query_file
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    adata_ref = sc.read_h5ad(ref_file)
    adata_query = sc.read_h5ad(query_file)
    if not adata_ref.var_names.equals(adata_query.var_names):
        raise ValueError("The query must use the same ordered 100 features as the reference")
    for block in (adata_ref, adata_query):
        block.obs[args.batch_key] = block.obs[args.batch_key].astype("category")
    sc.settings.verbosity = 3
    TISCOPE_projection(
        adata_ref=adata_ref,
        adata=adata_query,
        model_path=model_path,
        outdir=output_dir,
        slice_name=args.batch_key,
        batch_name=args.batch_key,
    )


if __name__ == "__main__":
    main()
