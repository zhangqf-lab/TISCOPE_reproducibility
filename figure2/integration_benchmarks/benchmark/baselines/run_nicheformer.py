import argparse
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import csr_matrix, issparse
from sklearn.utils import sparsefuncs
from anndata import AnnData
import anndata as ad
import os
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
import gc
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Dict, Any
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import pickle
import sys
from utils._integration_benchmark import get_adata, getNClusters
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
UTILS_DIR = BASE_DIR / "utils"
from nicheformer.models._nicheformer import Nicheformer
from nicheformer.models._nicheformer_fine_tune import NicheformerFineTune
from nicheformer.data.dataset import (
    NicheformerDataset,
    sf_normalize,
    _sub_tokenize_data,
)

config = {
    'checkpoint_path': '/path/to/pretrained_weights/nicheformer.ckpt', # Replace with your own checkpoint directory.
    'batch_size': 32,
    'max_seq_len': 2000, 
    'aux_tokens': 30, 
    'chunk_size': 1000, # to prevent OOM
    'num_workers': 4,
    'precision': 32,
    'embedding_layer': -1,  # Which layer to extract embeddings from (-1 for last layer)
    'embedding_name': 'embeddings',  # Name suffix for the embedding key in adata.obsm

    'max_epochs': 30,
    'lr': 1e-4,
    'warmup': 10,
    'gradient_clip_val': 1.0,
    'accumulate_grad_batches': 10,
    }


class NicheformerDataset_2tech(Dataset):
    """
    Dataset for Nicheformer with two technologies.

    Different cells are normalized using different technology means
    according to adata.obs['assay'].
    """

    def __init__(
        self,
        adata,
        technology_mean_1,
        technology_mean_2,
        tech_1,
        tech_2,
        split='train',
        max_seq_len=4096,
        aux_tokens=30,
        chunk_size=1000,
        metadata_fields=None
    ):
        """
        technology_mean_1 (np.array):
            Technology-specific mean vector for tech_1.
            Shape should be (n_genes,).

        technology_mean_2 (np.array):
            Technology-specific mean vector for tech_2.
            Shape should be (n_genes,).

        tech_1 (int):
            Label of technology 1 in adata.obs['assay'].

        tech_2 (int):
            Label of technology 2 in adata.obs['assay'].
        """
        self.adata = adata[adata.obs.nicheformer_split == split].copy()
        
        self.tech_1 = tech_1
        self.tech_2 = tech_2
        self.technology_mean_1 = np.asarray(technology_mean_1, dtype=np.float32).copy()
        self.technology_mean_2 = np.asarray(technology_mean_2, dtype=np.float32).copy()
        self.technology_mean_1[self.technology_mean_1 == 0] = 1
        self.technology_mean_2[self.technology_mean_2 == 0] = 1
        
        self.max_seq_len = max_seq_len
        self.aux_tokens = aux_tokens
        self.chunk_size = chunk_size
        self.metadata_fields = metadata_fields or {'obs': [], 'obsm': []}

        # Initialize storage for tokenized data
        self.n_cells = len(self.adata)
        self.tokens = None

        self._process_chunks()
        self._prepare_metadata()

    def _process_chunks(self):
        n_chunks = (self.n_cells + self.chunk_size - 1) // self.chunk_size
        tokens_list = []
        for chunk_idx in tqdm(range(n_chunks)):
            start_idx = chunk_idx * self.chunk_size
            end_idx = min((chunk_idx + 1) * self.chunk_size, self.n_cells)
            
            chunk_tokens = self._process_chunk(start_idx, end_idx)
            tokens_list.append(chunk_tokens)

            torch.cuda.empty_cache()
            gc.collect()

        self.tokens = np.concatenate(tokens_list, axis=0)

    def _process_chunk(self, start_idx, end_idx):
        chunk_adata = self.adata[start_idx:end_idx]

        if issparse(chunk_adata.X):
            x = chunk_adata.X.toarray()
        else:
            x = np.asarray(chunk_adata.X)
        
        x = np.nan_to_num(x)
        x = sf_normalize(x)

        # Technology-specific normalization
        assay = chunk_adata.obs['assay'].to_numpy()
        mask_1 = assay == self.tech_1
        mask_2 = assay == self.tech_2

        if np.any(mask_1):
            x[mask_1] = x[mask_1] / self.technology_mean_1.reshape(1, -1)

        if np.any(mask_2):
            x[mask_2] = x[mask_2] / self.technology_mean_2.reshape(1, -1)

        # Tokenize
        tokens = _sub_tokenize_data(x, self.max_seq_len, self.aux_tokens).astype(np.int32)
        return tokens

    def _prepare_metadata(self):
        self.metadata = {}

        # obs fields
        for field in self.metadata_fields.get('obs', []):
            self.metadata[field] = self.adata.obs[field].values

        # obsm fields
        for field in self.metadata_fields.get('obsm', []):
            if issparse(self.adata.obsm[field]):
                vectors = []
                for chunk_idx in range(0, self.n_cells, self.chunk_size):
                    end_idx = min(chunk_idx + self.chunk_size, self.n_cells)
                    chunk = self.adata.obsm[field][chunk_idx:end_idx].toarray()
                    vectors.append(chunk)
                self.metadata[field] = np.concatenate(vectors, axis=0)
            else:
                self.metadata[field] = self.adata.obsm[field]

    def __len__(self):
        return self.n_cells

    def __getitem__(self, idx):
        item = {
            'X': torch.tensor(self.tokens[idx])
        }

        for key, value in self.metadata.items():
            item[key] = torch.tensor(value[idx])

        return item


def prepare_technology_mean(technology_mean_):
    technology_mean_ = np.nan_to_num(technology_mean_)
    rounded_values = np.where((technology_mean_ % 1) >= 0.5, np.ceil(technology_mean_), np.floor(technology_mean_))
    technology_mean_ = np.where(technology_mean_ == 0, 1, rounded_values)
    return technology_mean_


def main(dset_list, output_path, mode='all', device=None):
    if device is None:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    
    save_dir = os.path.join(output_path, "nicheformer")
    os.makedirs(save_dir, exist_ok=True)

    for dset in tqdm(dset_list):
        adata = get_adata(dset)
        adata.obs['batch'] = adata.obs['batch'].astype('category')

        if 'counts' in adata.layers.keys():
            adata.X = adata.layers['counts'].copy()
        elif 'norm1e4' in adata.layers.keys():
            adata.X = adata.layers['norm1e4'].copy()
        else:
            X = adata.layers['log1p'].copy()
            if issparse(X):
                X = X.copy()
                X.data = np.exp(X.data) - 1
            else:
                X = np.exp(X) - 1
            lib = np.asarray(X.sum(axis=1)).ravel()
            lib[lib == 0] = 1
            scaling_factor = 1e4 / lib
            if issparse(X):
                sparsefuncs.inplace_row_scale(X, scaling_factor)
            else:
                X *= scaling_factor[:, None]
            adata.layers['norm1e4'] = X
            adata.X = adata.layers['norm1e4'].copy()
    
        adata.obs['modality'] = 4 # spatial
        if (dset in ['heart']):
            adata.obs['specie'] = 5 # human
        elif dset in [
            'AB', 'AD', 'mouse_brain_RS', 'mouse_brain_tech2', 'kidney', 'Liulab_heart'
        ]:
            adata.obs['specie'] = 6 # mouse
        else:
            raise KeyError
    
        if dset in ['AD', 'Liulab_heart', 'mouse_brain_RS']:
            adata.obs['assay'] = 15 # 10x transcription profiling
            technology_mean = np.load("/path/to/model_means/iss_mean_script.npy") # Replace with your own directory.
            technology_mean = prepare_technology_mean(technology_mean)
            
        elif dset in ['AB', 'heart', ]:
            adata.obs['assay'] = 7 # merfish
            technology_mean = np.load("/path/to/model_means/merfish_mean_script.npy") # Replace with your own directory.
            technology_mean = prepare_technology_mean(technology_mean)
            
        elif dset=='mouse_brain_tech2':
            nicheformer_assay = [7 if i=='MERFISH' else 9 for i in adata.obs['batch']]
            adata.obs['assay'] = nicheformer_assay
            technology_mean_1 = np.load("/path/to/model_means/merfish_mean_script.npy") # Replace with your own directory.
            technology_mean_1 = prepare_technology_mean(technology_mean_1)
            technology_mean_2 = np.load("/path/to/model_means/xenium_mean_script.npy") # Replace with your own directory.
            technology_mean_2 = prepare_technology_mean(technology_mean_2)
            
        else:
            raise KeyError
    
        # order genes
        if dset in ['heart']:
            reference = sc.read("/path/to/nicheformer_reference_anndata/model.h5ad") # Replace with your own directory.
            ensembl_order = reference.var.index.tolist()
            ensembl2name = pd.read_csv(UTILS_DIR / "ensembl2name.csv")
            ensembl2name = dict(zip(ensembl2name['query'], ensembl2name['symbol']))
            gene_order = [ensembl2name[g] for g in ensembl_order]
        
            def align_adata_to_model(adata_, model_gene_list):
                present_genes = adata_.var_names.intersection(model_gene_list)
                adata_sub = adata_[:, present_genes]
                
                df_aligned = pd.DataFrame(
                    adata_sub.X.toarray() if issparse(adata_sub.X) else adata_sub.X,
                    columns=present_genes,
                    index=adata_.obs_names
                )
                df_aligned = df_aligned.reindex(columns=model_gene_list, fill_value=0.0)
                
                new_adata_ = AnnData(X=csr_matrix(df_aligned.values), obs=adata_.obs)
                new_adata_.var_names = model_gene_list
                return new_adata_
        
            new_adata = align_adata_to_model(adata, gene_order)
        
        if dset in ['AD']:
            adata.var_names = adata.var_names.astype(str).str.capitalize()
        if dset in ['Liulab_heart']:
            if 'cell_border' in adata.obsm:
                del adata.obsm['cell_border']
            
        if dset in ['AD','AB','mouse_brain_tech2','mouse_brain_RS']:
            gene_mapper = pd.read_csv(
                UTILS_DIR / "mart_export.txt",
                sep=","
            ).drop_duplicates('Gene stable ID')
            name2mouseID = dict(zip(gene_mapper['Gene name'], gene_mapper['Gene stable ID']))
            name2humanID = dict(zip(gene_mapper['Gene name'], gene_mapper['Human gene stable ID']))
            gene_id = []
            for i in adata.var.index:
                if (i in name2humanID.keys()) and (name2humanID[i] is not None) and (not pd.isna(name2humanID[i])):
                    gene_id.append(name2humanID[i])
                elif (i in name2mouseID.keys()) and (name2mouseID[i] is not None) and (not pd.isna(name2mouseID[i])):
                    gene_id.append(name2mouseID[i])
                else:
                    gene_id.append(None)
        
            adata.var.index = gene_id
            adata = adata[:,~pd.isna(adata.var.index)].copy()
            dup = adata.var_names.duplicated(keep=False)
            adata = adata[:, ~dup].copy()
            
            reference = sc.read("/path/to/nicheformer_reference_anndata/model.h5ad") # Replace with your own directory.
            adata = adata[:,adata.var.index.isin(reference.var.index)].copy()
            adata = ad.concat([reference, adata], join='outer', axis=0)
            adata = adata[1:].copy()
            new_adata = adata.copy()
        
        if dset in ['Liulab_heart']:
            gene_mapper = pd.read_csv(
                UTILS_DIR / "mart_export.txt",
                sep=","
            ).drop_duplicates('Gene stable ID')
            mouseID2humanID = dict(zip(gene_mapper['Gene stable ID'], gene_mapper['Human gene stable ID']))
            gene_id = []
            for i in adata.var.index:
                if (i in mouseID2humanID.keys()) and (mouseID2humanID[i] is not None) and (not pd.isna(mouseID2humanID[i])):
                    gene_id.append(mouseID2humanID[i])
                else:
                    gene_id.append(i)
            adata.var.index = gene_id   
            adata = adata[:,~pd.isna(adata.var.index)].copy()
            dup = adata.var_names.duplicated(keep=False)
            adata = adata[:, ~dup].copy()
            
            reference = sc.read("/path/to/nicheformer_reference_anndata/model.h5ad") # Replace with your own directory.
            adata = adata[:,adata.var.index.isin(reference.var.index)].copy()
            adata = ad.concat([reference, adata], join='outer', axis=0)
            adata = adata[1:].copy()
            new_adata = adata.copy()       
            
    
        # zero-shot embeddings
        if mode in ['zeroshot', 'all']:
            new_adata.obs['nicheformer_split'] = 'keep'
            if dset=='mouse_brain_tech2':
                dataset = NicheformerDataset_2tech(
                    adata = new_adata,
                    technology_mean_1=technology_mean_1,
                    technology_mean_2=technology_mean_2,
                    tech_1 = 7,
                    tech_2 = 9,
                    split='keep',
                    max_seq_len=config.get('max_seq_len', 1500),
                    aux_tokens=config.get('aux_tokens', 30),
                    chunk_size=config.get('chunk_size', 1000),
                    metadata_fields={'obs': ['modality', 'specie', 'assay']}
                )
            else:
                dataset = NicheformerDataset(
                    adata = new_adata,
                    technology_mean = technology_mean,
                    split='keep',
                    max_seq_len=config.get('max_seq_len', 1500),
                    aux_tokens=config.get('aux_tokens', 30),
                    chunk_size=config.get('chunk_size', 1000),
                    metadata_fields={'obs': ['modality', 'specie', 'assay']}
                )
        
            dataloader = DataLoader(
                dataset,
                batch_size= config.get('batch_size', 10),
                shuffle=False,
                num_workers=config.get('num_workers', 4),
                pin_memory=True
            )
        
            # Load pre-trained model
            model = Nicheformer.load_from_checkpoint(checkpoint_path=config['checkpoint_path'], strict=False)
            model.to(device)
            model.eval()  # Set to evaluation mode
            
            embeddings = []
            with torch.no_grad():
                for batch in tqdm(dataloader):
                    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                            for k, v in batch.items()}
                    emb = model.get_embeddings(
                        batch=batch,
                        layer=config.get('embedding_layer', -1)  # Default to last layer
                    )
                    embeddings.append(emb.cpu().numpy())
            adata.obsm['nicheformer|zeroshot'] = np.concatenate(embeddings, axis=0)
        
            model.cpu()
            del model
            gc.collect()
            torch.cuda.empty_cache()    
    
            sc.pp.neighbors(adata, use_rep='nicheformer|zeroshot', key_added='neighbor|nicheformer|zeroshot', n_neighbors=20)
            sc.tl.umap(adata, neighbors_key='neighbor|nicheformer|zeroshot', key_added='umap|nicheformer|zeroshot')
            
            np.save(f'{save_dir}/nicheformer_zeroshot.{dset}.emb.npy', adata.obsm['nicheformer|zeroshot'])
            np.save(f'{save_dir}/nicheformer_zeroshot.{dset}.umap.npy', adata.obsm['umap|nicheformer|zeroshot'])
            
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
                neighbors_key=f'neighbor|nicheformer|zeroshot',
            )
            cluster = {'best_resolution':best_resolution, 'got_clusters_lst':got_clusters_lst} 
            with open(f'{save_dir}/nicheformer_zeroshot.{dset}.cluster.pkl', 'wb') as file:
                pickle.dump(cluster, file)
            adata.obs["cluster|zeroshot"] = got_clusters_lst
            adata.obs[['cluster|zeroshot']].to_csv(f'{save_dir}/nicheformer_zeroshot.{dset}.cluster.csv')
               
        
        if mode in ['finetune', 'all']:
            # fine-tune embeddings
            rng = np.random.default_rng(seed=42)
            val_idx = rng.choice(
                new_adata.n_obs,
                size=int(0.1 * new_adata.n_obs),
                replace=False
            )
            new_adata.obs['nicheformer_split'] = 'train'
            new_adata.obs.iloc[val_idx, new_adata.obs.columns.get_loc('nicheformer_split')] = 'val'
            
            if dset=='mouse_brain_tech2':
                train_dataset = NicheformerDataset_2tech(
                    adata = new_adata,
                    technology_mean_1=technology_mean_1,
                    technology_mean_2=technology_mean_2,
                    tech_1 = 7,
                    tech_2 = 9,
                    split='train',
                    max_seq_len=config.get('max_seq_len', 1500),
                    aux_tokens=config.get('aux_tokens', 30),
                    chunk_size=config.get('chunk_size', 1000),
                    metadata_fields={'obs': ['modality', 'specie', 'assay']}
                    )
                    
                val_dataset = NicheformerDataset_2tech(
                    adata = new_adata,
                    technology_mean_1=technology_mean_1,
                    technology_mean_2=technology_mean_2,
                    tech_1 = 7,
                    tech_2 = 9,
                    split='val',
                    max_seq_len=config.get('max_seq_len', 1500),
                    aux_tokens=config.get('aux_tokens', 30),
                    chunk_size=config.get('chunk_size', 1000),
                    metadata_fields={'obs': ['modality', 'specie', 'assay']}
                    )
                
            else:
                train_dataset = NicheformerDataset(
                    adata=new_adata,
                    technology_mean=technology_mean,
                    split='train',
                    max_seq_len=config.get('max_seq_len', 1500),
                    aux_tokens=config.get('aux_tokens', 30),
                    chunk_size=config.get('chunk_size', 1000),
                    metadata_fields={'obs': ['modality', 'specie', 'assay']}
                    )
                
                val_dataset = NicheformerDataset(
                    adata=new_adata,
                    technology_mean=technology_mean,
                    split='val',
                    max_seq_len=config.get('max_seq_len', 1500),
                    aux_tokens=config.get('aux_tokens', 30),
                    chunk_size=config.get('chunk_size', 1000),
                    metadata_fields={'obs': ['modality', 'specie', 'assay']}
                    )
    
            train_loader = DataLoader(
                train_dataset,
                batch_size=config['batch_size'],
                shuffle=True,
                num_workers=config.get('num_workers', 4),
                pin_memory=True
                )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=config['batch_size'],
                shuffle=False,
                num_workers=config.get('num_workers', 4),
                pin_memory=True
                )
    
            model = Nicheformer.load_from_checkpoint(checkpoint_path=config['checkpoint_path'])
            model.lr = config['lr']
            model.warmup = config['warmup']
            model.max_epochs = config['max_epochs']
            model.to(device)
            model.train()
    
            checkpoint_callback = ModelCheckpoint(
                dirpath=os.path.join(save_dir, f'{dset}/'),
                filename=f'nicheformer_finetune.{dset}',
                save_top_k=1,
                verbose=True,
                monitor='val_loss',
                mode='min'
            )
    
            trainer = pl.Trainer(
                max_epochs=config['max_epochs'],
                accelerator='gpu',
                devices=[int(device.split('cuda:')[-1])],
                strategy="auto",
                callbacks=[checkpoint_callback],  # Enable checkpoint callback
                default_root_dir=os.path.join(save_dir, f'{dset}/'),
                precision=config.get('precision', 32),
                gradient_clip_val=config.get('gradient_clip_val', 1.0),
                accumulate_grad_batches=config.get('accumulate_grad_batches', 10),
            )
    
            trainer.fit(
                model=model,
                train_dataloaders=train_loader,
                val_dataloaders=val_loader
            )
    
            model = Nicheformer.load_from_checkpoint(f"{save_dir}/{dset}/nicheformer_finetune.{dset}.ckpt")
            model.to(device)
            model.eval()
    
            new_adata.obs['nicheformer_split'] = 'keep'
            if dset=='mouse_brain_tech2':
                dataset = NicheformerDataset_2tech(
                    adata = new_adata,
                    technology_mean_1=technology_mean_1,
                    technology_mean_2=technology_mean_2,
                    tech_1 = 7,
                    tech_2 = 9,
                    split='keep',
                    max_seq_len=config.get('max_seq_len', 1500),
                    aux_tokens=config.get('aux_tokens', 30),
                    chunk_size=config.get('chunk_size', 1000),
                    metadata_fields={'obs': ['modality', 'specie', 'assay']}
                )
            else:
                dataset = NicheformerDataset(
                    adata = new_adata,
                    technology_mean = technology_mean,
                    split='keep',
                    max_seq_len=config.get('max_seq_len', 1500),
                    aux_tokens=config.get('aux_tokens', 30),
                    chunk_size=config.get('chunk_size', 1000),
                    metadata_fields={'obs': ['modality', 'specie', 'assay']}
                )
        
            dataloader = DataLoader(
                dataset,
                batch_size= config.get('batch_size', 10),
                shuffle=False,
                num_workers=config.get('num_workers', 4),
                pin_memory=True
            )
    
            embeddings = []
            with torch.no_grad():
                for batch in tqdm(dataloader):
                    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                            for k, v in batch.items()}
                    emb = model.get_embeddings(
                        batch=batch,
                        layer=config.get('embedding_layer', -1)  # Default to last layer
                    )
                    embeddings.append(emb.cpu().numpy())
            adata.obsm['nicheformer|finetune'] = np.concatenate(embeddings, axis=0)
    
            model.cpu()
            del model
            gc.collect()
            torch.cuda.empty_cache()    
    
            sc.pp.neighbors(adata, use_rep='nicheformer|finetune', key_added='neighbor|nicheformer|finetune', n_neighbors=20)
            sc.tl.umap(adata, neighbors_key='neighbor|nicheformer|finetune', key_added='umap|nicheformer|finetune')
            
            np.save(f'{save_dir}/nicheformer_finetune.{dset}.emb.npy', adata.obsm['nicheformer|finetune'])
            np.save(f'{save_dir}/nicheformer_finetune.{dset}.umap.npy', adata.obsm['umap|nicheformer|finetune'])
            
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
                neighbors_key=f'neighbor|nicheformer|finetune',
            )
            cluster = {'best_resolution':best_resolution, 'got_clusters_lst':got_clusters_lst} 
            with open(f'{save_dir}/nicheformer_finetune.{dset}.cluster.pkl', 'wb') as file:
                pickle.dump(cluster, file)
            adata.obs["cluster|finetune"] = got_clusters_lst
            adata.obs[['cluster|finetune']].to_csv(f'{save_dir}/nicheformer_finetune.{dset}.cluster.csv')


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
        "--mode",
        type=str,
        default="all",
        help="zeroshot, finetune, all",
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
        mode=args.mode,
        device=args.device
    )
        