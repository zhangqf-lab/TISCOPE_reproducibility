import argparse
import scanpy as sc
import pandas as pd
import numpy as np
import os
from tqdm import tqdm
import time
import pickle
from utils._integration_benchmark import get_adata, getNClusters
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
UTILS_DIR = BASE_DIR / "utils"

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
        sc.pp.neighbors(adata, use_rep='pca', key_added='neighbor|pca', n_neighbors=20)
        sc.tl.umap(adata, neighbors_key='neighbor|pca', key_added='umap|pca')
        
        np.save(f'{save_dir}/pca.{dset}.emb.npy', adata.obsm['pca'])
        np.save(f'{save_dir}/pca.{dset}.umap.npy', adata.obsm['umap|pca'])
        
        if dset == "AB":
            label_key = "tissue"
        elif dset == "AD":
            label_key = "tissue"
        elif dset == "mouse_brain_RS":
            label_key = "region"
        elif dset == "mouse_brain_tech2":
            label_key = "tissue_refine"
        elif dset == "heart":
            label_key = "communities"
        elif dset == 'Liulab_heart':
            adata.obs["tissue"] = adata.obs["structure"].astype(str)
            idx = adata[adata.obs["condition"] == "injure"].obs.index
            adata.obs.loc[idx, "tissue"] = "injure"
            label_key = 'tissue'
        N_clusters = adata.obs[label_key].nunique()
        print(f"Number of clusters in {dset}: {N_clusters}. Getting best resolution...")
        best_resolution, got_clusters_lst = getNClusters(
            adata, n_cluster=N_clusters, method="leiden", verbose=True, use_rapids=False,
            neighbors_key=f'neighbor|pca',
        )
        cluster = {'best_resolution':best_resolution, 'got_clusters_lst':got_clusters_lst} 
        with open(f'{save_dir}/pca.{dset}.cluster.pkl', 'wb') as file:
            pickle.dump(cluster, file)
        adata.obs["cluster"] = got_clusters_lst
        adata.obs[['cluster']].to_csv(f'{save_dir}/pca.{dset}.cluster.csv')
        
        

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
    
    
        
    