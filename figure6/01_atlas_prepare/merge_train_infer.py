import argparse

import scanpy as sc


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    print("Reading adata_train...")
    adata_train = sc.read_h5ad(f"{args.data_dir}/adata_train.h5ad")
    print("Reading adata_infer...")
    adata_infer = sc.read_h5ad(f"{args.data_dir}/adata_infer.h5ad")

    print("Merging...")
    adata_merged = sc.concat([adata_train, adata_infer], axis=0, label=None)

    print("Writing adata_merged...")
    adata_merged.write_h5ad(f"{args.data_dir}/adata.h5ad")
    print("Done.")


if __name__ == "__main__":
    main()
