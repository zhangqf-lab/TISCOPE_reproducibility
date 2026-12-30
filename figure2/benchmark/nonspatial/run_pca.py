import argparse
import scanpy as sc
import os
from tqdm import tqdm
import pickle
from pathlib import Path

from benchmark_io import DATA, get_adata, export_run

BASE_DIR = Path(__file__).resolve().parent
UTILS_DIR = DATA / "figure2" / "baselines"

def main(dset_list, output_path):
    save_dir = os.path.join(output_path, "pca")
    os.makedirs(save_dir, exist_ok=True)

    for dset in tqdm(dset_list):
        adata = get_adata(dset)
        if dset in ['Liulab_heart']:
            with open(UTILS_DIR / 'Liulab_heart_hvgs.pkl', 'rb') as file:
                hvg = pickle.load(file)
            adata = adata[:,adata.var['real_gene_name'].isin(hvg)].copy()

        elif adata.shape[1]>2000:
            sc.pp.highly_variable_genes(
                adata,
                n_top_genes=2000,
                flavor="seurat",
                batch_key="batch",
                layer='log1p'
            )
            adata = adata[:, adata.var["highly_variable"]].copy()
        adata.layers["scaled"] = sc.pp.scale(adata.layers["log1p"], copy=True)
        sc.pp.pca(adata, layer='scaled', key_added='pca')
        export_run(adata, dset, 'pca', save_dir)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="Dataset names",
    )

    parser.add_argument(
        "--output_path",
        type=str,
        default=str(BASE_DIR / "results"),
        help="Output directory",
    )

    args = parser.parse_args()

    main(
        dset_list=args.datasets,
        output_path=args.output_path,
    )
