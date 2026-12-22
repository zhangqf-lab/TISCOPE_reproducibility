import argparse
import os

import pandas as pd
import scanpy as sc


def build_parser():
    parser = argparse.ArgumentParser(description="Align genes in AnnData object to a given gene list.")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input .h5ad file.")
    parser.add_argument("--genes_file", type=str, required=True, help="Path to the output .txt file for gene list.")
    parser.add_argument("--output_file", type=str, required=True, help="Path to the output .h5ad file.")
    return parser


def main():
    args = build_parser().parse_args()
    input_file = args.input_file
    genes_file = args.genes_file
    output_file = args.output_file

    assert output_file.endswith(".h5ad")
    assert genes_file.endswith(".txt")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    print(f"Reading data from {input_file}...")
    adata = sc.read_h5ad(input_file)
    genes = open(genes_file, "r").read().splitlines()
    genes_in_data = [gene for gene in genes if gene in adata.var_names]
    genes_not_in_data = list(set(genes) - set(genes_in_data))
    genes_to_remove = list(set(adata.var_names) - set(genes_in_data))
    print(f"Number of genes to keep: {len(genes_in_data)}")
    print(f"Number of genes to remove: {len(genes_to_remove)}")
    print(f"Genes not found in data: {genes_not_in_data}, will be filled with zeros.")

    adata = adata[:, genes_in_data]
    print(f"Anndata shape after filtering: {adata.shape}")
    if len(genes_not_in_data) == 0:
        adata_combined = adata
    else:
        adata_fill = sc.AnnData(
            X=pd.DataFrame(0, index=adata.obs_names, columns=genes_not_in_data),
            obs=adata.obs.copy(),
            uns=adata.uns.copy(),
            obsm=adata.obsm.copy(),
            obsp=adata.obsp.copy(),
        )
        adata_combined = sc.concat([adata, adata_fill], axis=1, join="outer", fill_value=0)
        adata_combined = adata_combined[:, genes]  # reorder to original genes order
        adata_combined.obs = adata.obs.copy()  # ensure obs is correct
        adata_combined.uns = adata.uns.copy()
        adata_combined.obsm = adata.obsm.copy()
        adata_combined.obsp = adata.obsp.copy()
        print(f"Anndata shape after adding missing genes: {adata_combined.shape}")

    print(f"Writing filtered data to {output_file}...")
    adata_combined.write_h5ad(output_file)
    print("Done.")


if __name__ == "__main__":
    main()
