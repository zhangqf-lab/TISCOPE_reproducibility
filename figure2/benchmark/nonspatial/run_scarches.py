import argparse
import scanpy as sc
import numpy as np
import gc
import torch
import os
from tqdm import tqdm
import pickle
from pathlib import Path

from benchmark_io import DATA, get_adata, export_run

BASE_DIR = Path(__file__).resolve().parent
UTILS_DIR = DATA / "figure2" / "baselines"
import scarches as sca
from scarches.dataset.trvae.data_handling import remove_sparsity


def main(dset_list, output_path, device=None):
    """
    https://github.com/theislab/scarches/blob/master/notebooks/trVAE_zenodo_pipeline.ipynb
    """
    if device is None:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if device != 'cpu':
        torch.cuda.set_device(device)

    save_dir = os.path.join(output_path, "scarches")
    os.makedirs(save_dir, exist_ok=True)

    for dset in tqdm(dset_list):
        adata = get_adata(dset)
        adata.obs['batch'] = adata.obs['batch'].astype('category')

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

        assert 'counts' in adata.layers.keys()
        adata.X = adata.layers['counts'].copy()
        adata = remove_sparsity(adata)
        adata.X = adata.X.astype(np.float32)
        sca.models.SCVI.setup_anndata(adata, batch_key='batch')
        vae = sca.models.SCVI(
                adata,
                n_layers=2,
                encode_covariates=True,
                deeply_inject_covariates=False,
                use_layer_norm="both",
                use_batch_norm="none",
            )
        vae.train()

        adata.obsm['scarches'] = vae.get_latent_representation()

        vae.to_device("cpu")
        del vae
        gc.collect()
        torch.cuda.empty_cache()

        export_run(adata, dset, 'scarches', save_dir)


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
