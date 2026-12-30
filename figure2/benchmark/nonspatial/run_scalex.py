import argparse
import scanpy as sc
import numpy as np
from sklearn.preprocessing import MaxAbsScaler
import gc
import torch
import os
from tqdm import tqdm
import pickle
import sys
from pathlib import Path

from benchmark_io import DATA, get_adata, export_run

BASE_DIR = Path(__file__).resolve().parent
UTILS_DIR = DATA / "figure2" / "baselines"
sys.path.insert(0, str(BASE_DIR.parents[2] / "figure3/projection/SCALEX"))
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

        export_run(adata, dset, 'scalex', save_dir)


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
