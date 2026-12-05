import argparse
import os

import pandas as pd
import scanpy as sc
from tqdm.auto import tqdm


def make_parser():
    parser = argparse.ArgumentParser(description="Get top genes based on cutoffs.")
    parser.add_argument("--output_file", required=True, help="Output file path for the top genes.")
    parser.add_argument("--count_cutoff", type=int, default=None)
    parser.add_argument("--prob_cutoff", type=float, default=None)
    parser.add_argument("--top_cutoff", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main():
    args = make_parser().parse_args()
    gene_info = pd.read_csv("/hdd1/ningweixi/spatial/novae/merged/novae_human_genes.csv", index_col=0)
    output_file = args.output_file
    assert output_file.endswith(".txt"), "Output file must be a .txt file."
    output_dir = os.path.dirname(output_file)

    count_cutoff = args.count_cutoff
    prob_cutoff = args.prob_cutoff
    top_cutoff = args.top_cutoff
    # assert that only one and at least one of the three cutoffs is provided
    cutoff_args = [count_cutoff, prob_cutoff, top_cutoff]
    assert sum([arg is not None for arg in cutoff_args]) == 1, "Please provide exactly one of --count_cutoff, --prob_cutoff, or --top_cutoff."

    print("Selecting genes based on cutoff...")
    if count_cutoff is not None:
        genes = gene_info.loc[gene_info["count"] >= count_cutoff, "gene"].tolist()
    elif prob_cutoff is not None:
        genes = gene_info.loc[gene_info["probability"] >= prob_cutoff, "gene"].tolist()
    elif top_cutoff is not None:
        genes = gene_info.nlargest(top_cutoff, "count")["gene"].tolist()
    else:
        raise ValueError("Please provide at least one of --count_cutoff, --prob_cutoff, or --top_cutoff.")
    print(f"Number of genes selected: {len(genes)}")
    print(f"Smallest count: {gene_info.loc[gene_info['gene'].isin(genes), 'count'].min()}")
    print(f"Smallest probability: {gene_info.loc[gene_info['gene'].isin(genes), 'probability'].min()}")

    if args.dry_run:
        return

    os.makedirs(output_dir, exist_ok=True)
    print("Writing genes to output file...")
    with open(output_file, "w") as f:
        for gene in genes:
            f.write(f"{gene}\n")

    print("Done.")


if __name__ == "__main__":
    main()
