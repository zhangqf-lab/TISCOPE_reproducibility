import argparse
import scanpy as sc
import pandas as pd
import numpy as np
from sklearn.preprocessing import maxabs_scale, MaxAbsScaler
import gc
import torch
import os
import time
from tqdm import tqdm
import pickle
import sys
from utils._integration_benchmark import get_adata, getNClusters
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
UTILS_DIR = BASE_DIR / "utils"
from scalex.data import SingleCellDataset, DataLoader, BatchSampler
from scalex.net.vae import VAE
from scalex.net.utils import EarlyStopping

def main(dset_list, output_path, device=None):
    np.random.seed(124)
    torch.manual_seed(124)
    if device is None:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if device != 'cpu':
        torch.cuda.set_device(device)

    save_dir = os.path.join(output_path, "scalex")
    os.makedirs(save_dir, exist_ok=True)
    
    for dset in tqdm(dset_list):
        adata = get_adata(dset)
        adata.obs['batch'] = adata.obs['batch'].astype('category')
        
        adata = adata[:, [gene for gene in adata.var_names if not str(gene).startswith(tuple(['ERCC', 'MT-', 'mt-']))]].copy()
        if dset in ['Liulab_heart']:
            with open(UTILS_DIR / 'Liulab_heart_hvgs.pkl', 'rb') as file:
                hvg = pickle.load(file)
            adata = adata[:,adata.var['real_gene_name'].isin(hvg)].copy()
            
        elif adata.shape[1] > 2000:
            sc.pp.highly_variable_genes(
                adata, 
                layer='log1p', 
                n_top_genes=2000, 
                batch_key='batch'
            )
            adata = adata[:, adata.var["highly_variable"]].copy()
        adata.X = adata.layers['log1p'].copy()
        adata.X = MaxAbsScaler().fit_transform(adata.X)
    
        scdata = SingleCellDataset(adata, use_layer='X') # Wrap AnnData into Pytorch Dataset
        trainloader = DataLoader(
            scdata, 
            batch_size=64, 
            drop_last=True, 
            shuffle=True, 
            num_workers=4,
        )
        batch_sampler = BatchSampler(64, adata.obs['batch'], drop_last=False)
        testloader = DataLoader(scdata, batch_sampler=batch_sampler, num_workers=4)
    
        early_stopping = EarlyStopping(
            patience=10, 
            checkpoint_file=os.path.join(f'{save_dir}/scalex.{dset}.model.pt')
        )
        
        # model config
        x_dim = adata.shape[1]
        n_domain = len(adata.obs['batch'].cat.categories)
        enc = [['fc', 1024, 1, 'relu'],['fc', 10, '', '']]
        dec = [['fc', x_dim, n_domain, 'sigmoid']]
    
        model = VAE(enc, dec, n_domain=n_domain)
    
        model.fit(
            trainloader, 
            lr=2e-4, 
            max_iteration=30000, 
            device=device, 
            early_stopping=early_stopping, 
            verbose=False,
        )
        
        adata.obsm['scalex'] = model.encodeBatch(testloader, device=device, eval=False) # save latent rep
    
        model.to('cpu')
        del model
        gc.collect()
        torch.cuda.empty_cache()
        
        sc.pp.neighbors(adata, use_rep='scalex', key_added='neighbor|scalex', n_neighbors=20)
        sc.tl.umap(adata, neighbors_key='neighbor|scalex', key_added='umap|scalex')
    
        np.save(f'{save_dir}/scalex.{dset}.emb.npy', adata.obsm['scalex'])
        np.save(f'{save_dir}/scalex.{dset}.umap.npy', adata.obsm['umap|scalex'])
        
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
            neighbors_key=f'neighbor|scalex',
        )
        cluster = {'best_resolution':best_resolution, 'got_clusters_lst':got_clusters_lst} 
        with open(f'{save_dir}/scalex.{dset}.cluster.pkl', 'wb') as file:
            pickle.dump(cluster, file)
        adata.obs["cluster"] = got_clusters_lst
        adata.obs[['cluster']].to_csv(f'{save_dir}/scalex.{dset}.cluster.csv')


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

    parser.add_argument(
        "--device",
        type=str,
        required=False,
        help="device",
    )
        
    args = parser.parse_args()
    
    main(
        dset_list=args.datasets,
        output_path=args.output_path,
        device=args.device
    )