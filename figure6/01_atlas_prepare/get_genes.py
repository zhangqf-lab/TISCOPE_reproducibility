import argparse

import scanpy as sc


def build_parser():
    parser = argparse.ArgumentParser(description="Extract gene list from AnnData object.")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input .h5ad file.")
    parser.add_argument("--output_file", type=str, required=True, help="Path to the output .txt file for gene list.")
    return parser


def main():
    args = build_parser().parse_args()
    input_file = args.input_file
    output_file = args.output_file
    assert output_file.endswith(".txt")

    print(f"Reading data from {input_file}...")
    adata = sc.read_h5ad(input_file)
    gene_list = adata.var_names.tolist()
    with open(output_file, "w") as f:
        for gene in gene_list:
            f.write(f"{gene}\n")
    print(f"Gene list written to {output_file}.")


if __name__ == "__main__":
    main()
