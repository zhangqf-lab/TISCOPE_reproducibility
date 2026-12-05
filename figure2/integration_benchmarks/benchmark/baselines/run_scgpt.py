import argparse
import scanpy as sc
from anndata import AnnData
import pandas as pd
import numpy as np
import os
from tqdm import tqdm
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from scipy.sparse import issparse
from typing import List, Tuple, Dict, Union, Optional
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import gc
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
import sys
from utils._integration_benchmark import get_adata, getNClusters
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
UTILS_DIR = BASE_DIR / "utils"
import scgpt as scg
from scgpt import SubsetsBatchSampler
from scgpt.utils import set_seed, load_pretrained, eval_scib_metrics
from scgpt.tokenizer import tokenize_and_pad_batch, random_mask_value
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.preprocess import Preprocessor, _digitize
from scgpt.model import TransformerModel, AdversarialDiscriminator
from scgpt.loss import (
    masked_mse_loss,
    masked_relative_error,
    criterion_neg_log_bernoulli,
)
import time
import copy
import pickle


# fine-tune parameters
mask_ratio = 0.4
mask_value = -1
pad_value = -2  # donot change
n_input_bins = 51  # discretize gene expression
n_hvg = 2000  # number of highly variable genes
max_seq_len = n_hvg + 1
per_seq_batch_sample = True
ecs_thres = 0. # Elastic cell similarity objective, 0.0 to 1.0, 0.0 to disable
GEPC = True  # Gene expression modelling for cell objective
explicit_zero_prob = True  # whether explicit bernoulli for zeros
DSBN = True  # Domain-spec batchnorm
dab_weight=1.0 # DAR objective weight for batch correction

batch_size = 128
epoches = 30


def main(dset_list, output_path, device=None):
    """
    https://github.com/bowang-lab/scGPT/blob/main/tutorials/Tutorial_Integration.ipynb
    """
    if device is None:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    
    save_dir = os.path.join(output_path, "scgpt")
    os.makedirs(save_dir, exist_ok=True)
    
    set_seed(42)
    
    # pre-train model
    model_dir = Path('/path/to/pretrained_weights/WholeHuman/') # Replace with your own checkpoint directory.
    model_config_file = model_dir / "args.json"
    model_file = model_dir / "best_model.pt"
    vocab_file = model_dir / "vocab.json"
    
    vocab = GeneVocab.from_file(vocab_file) # this takes a long time
    pad_token = "<pad>"
    special_tokens = [pad_token, "<cls>", "<eoc>"]
    for s in special_tokens:
        if s not in vocab:
            vocab.append_token(s)
    
    # for each dataset
    for dset in tqdm(dset_list):
        adata = get_adata(dset)
        adata.obs['batch'] = adata.obs['batch'].astype('category')
        
        # 
        if dset in ['AB','mouse_brain_RS','mouse_brain_tech2']:
            with open(UTILS_DIR / 'mouse2human.pkl', 'rb') as file:
                mouse2human = pickle.load(file)
            adata.var['mouse_gene_name'] = adata.var.index
            adata.var['human_gene_name'] = [mouse2human[i] for i in adata.var['mouse_gene_name']]
            adata = adata[:,~pd.isna(adata.var['human_gene_name'])].copy()
            adata.var.index = adata.var['human_gene_name'].tolist().copy()
        elif dset in ['Liulab_heart']:
            with open(UTILS_DIR / 'mouse2human.pkl', 'rb') as file:
                mouse2human = pickle.load(file)
            adata.var['mouse_gene_name'] = adata.var['real_gene_name']
            human_gene_name = []
            for i in adata.var['real_gene_name']:
                if (i in mouse2human.keys()) and (mouse2human[i] is not None) and (not pd.isna(mouse2human[i])):
                    human_gene_name.append(mouse2human[i])
                else:
                    human_gene_name.append(None)
            adata.var['human_gene_name'] = human_gene_name
            adata = adata[:,~pd.isna(adata.var['human_gene_name'])].copy()
            adata.var.index = adata.var['human_gene_name'].tolist().copy()
        elif dset in ['AD']:
            adata.var_names = adata.var_names.astype(str).str.capitalize()
            with open(UTILS_DIR / 'mouse2human.pkl', 'rb') as file:
                mouse2human = pickle.load(file)
            adata.var['mouse_gene_name'] = adata.var.index
            adata.var['human_gene_name'] = [mouse2human[i] for i in adata.var['mouse_gene_name']]
            adata = adata[:,~pd.isna(adata.var['human_gene_name'])].copy()
            adata.var.index = adata.var['human_gene_name'].tolist().copy()
        
        adata.obs["str_batch"] = adata.obs['batch'].astype(str)
        batch_id_labels = adata.obs["str_batch"].astype("category").cat.codes.values
        adata.obs["batch_id"] = batch_id_labels
        adata.var["gene_name"] = adata.var.index.tolist()
        
        # map gene names to vocab
        adata.var["id_in_vocab"] = [
            1 if gene in vocab else -1 for gene in adata.var["gene_name"]
            ]
        gene_ids_in_vocab = np.array(adata.var["id_in_vocab"])
        print(
                f"match {np.sum(gene_ids_in_vocab >= 0)}/{len(gene_ids_in_vocab)} genes "
                f"in vocabulary of size {len(vocab)}."
            )
        adata = adata[:, adata.var["id_in_vocab"] >= 0].copy()
        
        # discretize gene expression (save in `X_binned`)
        filter_gene_by_counts = 3
        if 'counts' in adata.layers.keys():
            adata.X = adata.layers['counts'].copy()
            data_is_raw = True
            preprocessor = Preprocessor(
                use_key = "X",  # the key in adata.layers to use as raw data
                filter_gene_by_counts = filter_gene_by_counts,  # step 1
                filter_cell_by_counts = False,  # step 2
                normalize_total = 1e4,  # 3. whether to normalize the raw data and to what sum
                result_normed_key = "X_normed",  # the key in adata.layers to store the normalized data
                log1p = data_is_raw,  # 4. whether to log1p the normalized data
                result_log1p_key = "X_log1p",
                subset_hvg = n_hvg,  # 5. whether to subset the raw data to highly variable genes
                hvg_flavor = "seurat_v3" if data_is_raw else "cell_ranger",
                binning = n_input_bins,  # 6. whether to bin the raw data and to what number of bins
                result_binned_key = "X_binned",  # the key in adata.layers to store the binned data
            )
            preprocessor(adata, batch_key = "str_batch")
        
        else:
            adata.X = adata.layers['log1p'].copy()
            sc.pp.filter_genes(
                adata,
                min_counts = filter_gene_by_counts
            )
            # sc.pp.filter_cells(
            #     adata,
            #     min_counts = None,
            # )
            
            sc.pp.highly_variable_genes(
                adata,
                layer = 'log1p',
                n_top_genes = n_hvg,
                batch_key = 'str_batch',
                flavor = 'cell_ranger',
                subset = True,
            )
            
            n_bins = n_input_bins  # NOTE: the first bin is always a spectial for zero
            binned_rows = []
            bin_edges = []
            from scanpy.get import _get_obs_rep, _set_obs_rep
            layer_data = adata.X.copy()
            layer_data = layer_data.toarray() if issparse(layer_data) else layer_data
            if layer_data.min() < 0:
                raise ValueError(
                    f"Assuming non-negative data, but got min value {layer_data.min()}."
                )
            for row in layer_data:
                if row.max() == 0:
                    print(
                        "The input data contains all zero rows. Please make sure "
                        "this is expected. You can use the `filter_cell_by_counts` "
                        "arg to filter out all zero rows."
                    )
                    binned_rows.append(np.zeros_like(row, dtype=np.int64))
                    bin_edges.append(np.array([0] * n_bins))
                    continue
                non_zero_ids = row.nonzero()
                non_zero_row = row[non_zero_ids]
                bins = np.quantile(non_zero_row, np.linspace(0, 1, n_bins - 1))
                # bins = np.sort(np.unique(bins))
                # NOTE: comment this line for now, since this will make the each category
                # has different relative meaning across datasets
                non_zero_digits = _digitize(non_zero_row, bins)
                assert non_zero_digits.min() >= 1
                assert non_zero_digits.max() <= n_bins - 1
                binned_row = np.zeros_like(row, dtype=np.int64)
                binned_row[non_zero_ids] = non_zero_digits
                binned_rows.append(binned_row)
                bin_edges.append(np.concatenate([[0], bins]))
            adata.layers["X_binned"] = np.stack(binned_rows)
            adata.obsm["bin_edges"] = np.stack(bin_edges)
        
        
        vocab.set_default_index(vocab["<pad>"])
        genes = adata.var["gene_name"].tolist()
        gene_ids = np.array(vocab(genes), dtype=int)
        
        
        # zero-shot embeddings
        with open(model_config_file, "r") as f:
            model_configs = json.load(f)
            
        model = TransformerModel(
            ntoken=len(vocab),
            d_model=model_configs["embsize"],
            nhead=model_configs["nheads"],
            d_hid=model_configs["d_hid"],
            nlayers=model_configs["nlayers"],
            nlayers_cls=model_configs["n_layers_cls"],
            n_cls=1,
            vocab=vocab,
            dropout=model_configs["dropout"],
            pad_token=model_configs["pad_token"],
            pad_value=model_configs["pad_value"],
            do_mvc=True,
            do_dab=False,
            use_batch_labels=False,
            domain_spec_batchnorm=False,
            explicit_zero_prob=False,
            use_fast_transformer=True,
            fast_transformer_backend="flash",
            pre_norm=False,
        )
        load_pretrained(model, torch.load(model_file, map_location=device), verbose=False)
        model.to(device)
        model.eval()
        
        all_counts = (
            adata.layers['X_binned'].toarray()
            if issparse(adata.layers['X_binned'])
            else adata.layers['X_binned']
        )
        tokenized_all = tokenize_and_pad_batch(
            all_counts,
            gene_ids,
            max_len=max_seq_len,
            vocab=vocab,
            pad_token=pad_token,
            pad_value=pad_value,
            append_cls=True,  # append <cls> token at the beginning
            include_zero_gene=False,
        )
        all_gene_ids, all_values = tokenized_all["genes"], tokenized_all["values"]
        src_key_padding_mask = all_gene_ids.eq(vocab[pad_token])
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
            cell_embeddings = model.encode_batch(
                all_gene_ids,
                all_values.float(),
                src_key_padding_mask=src_key_padding_mask,
                batch_size=64,
                time_step=0,
                return_np=True,
            )
            cell_embeddings = cell_embeddings / np.linalg.norm(
                cell_embeddings, axis=1, keepdims=True
            )
            adata.obsm["scgpt|zeroshot"] = cell_embeddings
        
        model.cpu()
        del model
        gc.collect()
        torch.cuda.empty_cache()
        
        sc.pp.neighbors(adata, use_rep='scgpt|zeroshot', key_added='neighbor|scgpt|zeroshot', n_neighbors=20)
        sc.tl.umap(adata, neighbors_key='neighbor|scgpt|zeroshot', key_added='umap|scgpt|zeroshot')
        
        np.save(f'{save_dir}/scgpt_zeroshot.{dset}.emb.npy', adata.obsm['scgpt|zeroshot'])
        np.save(f'{save_dir}/scgpt_zeroshot.{dset}.umap.npy', adata.obsm['umap|scgpt|zeroshot'])
        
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
            neighbors_key=f'neighbor|scgpt|zeroshot',
        )
        cluster = {'best_resolution':best_resolution, 'got_clusters_lst':got_clusters_lst} 
        with open(f'{save_dir}/scgpt_zeroshot.{dset}.cluster.pkl', 'wb') as file:
            pickle.dump(cluster, file)
        adata.obs["cluster|zeroshot"] = got_clusters_lst
        adata.obs[['cluster|zeroshot']].to_csv(f'{save_dir}/scgpt_zeroshot.{dset}.cluster.csv')
        
        
        # fine-tune embeddings
        all_counts = (
            adata.layers['X_binned'].toarray()
            if issparse(adata.layers['X_binned'])
            else adata.layers['X_binned']
        )
        batch_ids = adata.obs["batch_id"].tolist()
        num_batch_types = len(set(batch_ids))
        batch_ids = np.array(batch_ids)
        
        (
            train_data,
            valid_data,
            # train_celltype_labels,
            # valid_celltype_labels,
            train_batch_labels,
            valid_batch_labels,
        ) = train_test_split(
            # all_counts, celltypes_labels, batch_ids, test_size=0.1, shuffle=True
            all_counts, batch_ids, test_size=0.1, shuffle=True
        )
        
        vocab.set_default_index(vocab["<pad>"])
        genes = adata.var["gene_name"].tolist()
        gene_ids = np.array(vocab(genes), dtype=int)
        
        tokenized_train = tokenize_and_pad_batch(
            train_data,
            gene_ids,
            max_len=max_seq_len,
            vocab=vocab,
            pad_token=pad_token,
            pad_value=pad_value,
            append_cls=True,  # append <cls> token at the beginning
            include_zero_gene=False,
        )
        tokenized_valid = tokenize_and_pad_batch(
            valid_data,
            gene_ids,
            max_len=max_seq_len,
            vocab=vocab,
            pad_token=pad_token,
            pad_value=pad_value,
            append_cls=True,
            include_zero_gene=False,
        )
        
        logger = scg.logger

        def prepare_data(sort_seq_batch=False) -> Tuple[Dict[str, torch.Tensor]]:
            masked_values_train = random_mask_value(
                tokenized_train["values"],
                mask_ratio=mask_ratio,
                mask_value=mask_value,
                pad_value=pad_value,
            )
            masked_values_valid = random_mask_value(
                tokenized_valid["values"],
                mask_ratio=mask_ratio,
                mask_value=mask_value,
                pad_value=pad_value,
            )
            print(
                f"random masking at epoch {epoch:3d}, ratio of masked values in train: ",
                f"{(masked_values_train == mask_value).sum() / (masked_values_train - pad_value).count_nonzero():.4f}",
            )
        
            input_gene_ids_train, input_gene_ids_valid = (
                tokenized_train["genes"],
                tokenized_valid["genes"],
            )
            input_values_train, input_values_valid = masked_values_train, masked_values_valid
            target_values_train, target_values_valid = (
                tokenized_train["values"],
                tokenized_valid["values"],
            )
        
            tensor_batch_labels_train = torch.from_numpy(train_batch_labels).long()
            tensor_batch_labels_valid = torch.from_numpy(valid_batch_labels).long()
        
            if sort_seq_batch:
                train_sort_ids = np.argsort(train_batch_labels)
                input_gene_ids_train = input_gene_ids_train[train_sort_ids]
                input_values_train = input_values_train[train_sort_ids]
                target_values_train = target_values_train[train_sort_ids]
                tensor_batch_labels_train = tensor_batch_labels_train[train_sort_ids]
        
                valid_sort_ids = np.argsort(valid_batch_labels)
                input_gene_ids_valid = input_gene_ids_valid[valid_sort_ids]
                input_values_valid = input_values_valid[valid_sort_ids]
                target_values_valid = target_values_valid[valid_sort_ids]
                tensor_batch_labels_valid = tensor_batch_labels_valid[valid_sort_ids]
        
            train_data_pt = {
                "gene_ids": input_gene_ids_train,
                "values": input_values_train,
                "target_values": target_values_train,
                "batch_labels": tensor_batch_labels_train,
            }
            valid_data_pt = {
                "gene_ids": input_gene_ids_valid,
                "values": input_values_valid,
                "target_values": target_values_valid,
                "batch_labels": tensor_batch_labels_valid,
            }
        
            return train_data_pt, valid_data_pt
        
        # dataset
        class SeqDataset(Dataset):
            def __init__(self, data: Dict[str, torch.Tensor]):
                self.data = data
        
            def __len__(self):
                return self.data["gene_ids"].shape[0]
        
            def __getitem__(self, idx):
                return {k: v[idx] for k, v in self.data.items()}
        
        
        # data_loader
        def prepare_dataloader(
            data_pt: Dict[str, torch.Tensor],
            batch_size: int,
            shuffle: bool = False,
            intra_domain_shuffle: bool = False,
            drop_last: bool = False,
            num_workers: int = 0,
        ) -> DataLoader:
            dataset = SeqDataset(data_pt)
        
            if per_seq_batch_sample:
                # find the indices of samples in each seq batch
                subsets = []
                batch_labels_array = data_pt["batch_labels"].numpy()
                for batch_label in np.unique(batch_labels_array):
                    batch_indices = np.where(batch_labels_array == batch_label)[0].tolist()
                    subsets.append(batch_indices)
                data_loader = DataLoader(
                    dataset=dataset,
                    batch_sampler=SubsetsBatchSampler(
                        subsets,
                        batch_size,
                        intra_subset_shuffle=intra_domain_shuffle,
                        inter_subset_shuffle=shuffle,
                        drop_last=drop_last,
                    ),
                    num_workers=num_workers,
                    pin_memory=True,
                )
                return data_loader
        
            data_loader = DataLoader(
                dataset=dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                drop_last=drop_last,
                num_workers=num_workers,
                pin_memory=True,
            )
            return data_loader
            
        def train(model: nn.Module, loader: DataLoader) -> None:
            """
            Train the model for one epoch.
            """
            model.train()
            total_loss, total_mse, total_gepc = 0.0, 0.0, 0.0
            total_error = 0.0
            log_interval = 100
            start_time = time.time()
        
            num_batches = len(loader)
            for batch, batch_data in enumerate(loader):
                input_gene_ids = batch_data["gene_ids"].to(device)
                input_values = batch_data["values"].to(device)
                target_values = batch_data["target_values"].to(device)
                batch_labels = batch_data["batch_labels"].to(device)
        
                src_key_padding_mask = input_gene_ids.eq(vocab[pad_token])
                with torch.cuda.amp.autocast(enabled=True):
                    output_dict = model(
                        input_gene_ids,
                        input_values,
                        src_key_padding_mask=src_key_padding_mask,
                        batch_labels=batch_labels if DSBN else None,
                        MVC=GEPC,
                        ECS=ecs_thres > 0,  # Elastic cell similarity objective, 0.0 to 1.0, 0.0 to disable
                    )
        
                    masked_positions = input_values.eq(mask_value)  # the postions to predict
                    loss = loss_mse = criterion(
                        output_dict["mlm_output"], target_values, masked_positions
                    )
                    metrics_to_log = {"train/mse": loss_mse.item()}
                    if explicit_zero_prob:
                        loss_zero_log_prob = criterion_neg_log_bernoulli(
                            output_dict["mlm_zero_probs"], target_values, masked_positions
                        )
                        loss = loss + loss_zero_log_prob
                        metrics_to_log.update({"train/nzlp": loss_zero_log_prob.item()})
                    if GEPC:
                        loss_gepc = criterion(
                            output_dict["mvc_output"], target_values, masked_positions
                        )
                        loss = loss + loss_gepc
                        metrics_to_log.update({"train/mvc": loss_gepc.item()})
                    if GEPC and explicit_zero_prob:
                        loss_gepc_zero_log_prob = criterion_neg_log_bernoulli(
                            output_dict["mvc_zero_probs"], target_values, masked_positions
                        )
                        loss = loss + loss_gepc_zero_log_prob
                        metrics_to_log.update(
                            {"train/mvc_nzlp": loss_gepc_zero_log_prob.item()}
                        )
                    if ecs_thres > 0:
                        loss_ecs = 10 * output_dict["loss_ecs"]
                        loss = loss + loss_ecs
                        metrics_to_log.update({"train/ecs": loss_ecs.item()})
                    loss_dab = criterion_dab(output_dict["dab_output"], batch_labels)
                    loss = loss + dab_weight * loss_dab
                    metrics_to_log.update({"train/dab": loss_dab.item()})
        
                model.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                with warnings.catch_warnings(record=True) as w:
                    warnings.filterwarnings("always")
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        1.0,
                        error_if_nonfinite=False if scaler.is_enabled() else True,
                    )
                    if len(w) > 0:
                        logger.warning(
                            f"Found infinite gradient. This may be caused by the gradient "
                            f"scaler. The current scale is {scaler.get_scale()}. This warning "
                            "can be ignored if no longer occurs after autoscaling of the scaler."
                        )
                scaler.step(optimizer)
                scaler.update()
        
                # wandb.log(metrics_to_log)
        
                with torch.no_grad():
                    mre = masked_relative_error(
                        output_dict["mlm_output"], target_values, masked_positions
                    )
        
                total_loss += loss.item()
                total_mse += loss_mse.item()
                total_gepc += loss_gepc.item() if GEPC else 0.0
                total_error += mre.item()
                if batch % log_interval == 0 and batch > 0:
                    lr = scheduler.get_last_lr()[0]
                    ms_per_batch = (time.time() - start_time) * 1000 / log_interval
                    cur_loss = total_loss / log_interval
                    cur_mse = total_mse / log_interval
                    cur_gepc = total_gepc / log_interval if GEPC else 0.0
                    cur_error = total_error / log_interval
                    # ppl = math.exp(cur_loss)
                    logger.info(
                        f"| epoch {epoch:3d} | {batch:3d}/{num_batches:3d} batches | "
                        f"lr {lr:05.4f} | ms/batch {ms_per_batch:5.2f} | "
                        f"loss {cur_loss:5.2f} | mse {cur_mse:5.2f} | mre {cur_error:5.2f} |"
                        + (f"gepc {cur_gepc:5.2f} |" if GEPC else "")
                    )
                    total_loss = 0
                    total_mse = 0
                    total_gepc = 0
                    total_error = 0
                    start_time = time.time()
        
        
        # def define_wandb_metrcis():
        #     wandb.define_metric("valid/mse", summary="min", step_metric="epoch")
        #     wandb.define_metric("valid/mre", summary="min", step_metric="epoch")
        #     wandb.define_metric("valid/dab", summary="min", step_metric="epoch")
        #     wandb.define_metric("valid/sum_mse_dab", summary="min", step_metric="epoch")
        #     wandb.define_metric("test/avg_bio", summary="max")
        
        
        def evaluate(model: nn.Module, loader: DataLoader) -> float:
            """
            Evaluate the model on the evaluation data.
            """
            model.eval()
            total_loss = 0.0
            total_error = 0.0
            total_dab = 0.0
            total_num = 0
            with torch.no_grad():
                for batch_data in loader:
                    input_gene_ids = batch_data["gene_ids"].to(device)
                    input_values = batch_data["values"].to(device)
                    target_values = batch_data["target_values"].to(device)
                    batch_labels = batch_data["batch_labels"].to(device)
        
                    src_key_padding_mask = input_gene_ids.eq(vocab[pad_token])
                    with torch.cuda.amp.autocast(enabled=True):
                        output_dict = model(
                            input_gene_ids,
                            input_values,
                            src_key_padding_mask=src_key_padding_mask,
                            batch_labels=batch_labels if DSBN else None,
                        )
                        output_values = output_dict["mlm_output"]
        
                        masked_positions = input_values.eq(mask_value)
                        loss = criterion(output_values, target_values, masked_positions)
                        loss_dab = criterion_dab(output_dict["dab_output"], batch_labels)
        
                    total_loss += loss.item() * len(input_gene_ids)
                    total_error += masked_relative_error(
                        output_values, target_values, masked_positions
                    ).item() * len(input_gene_ids)
                    total_dab += loss_dab.item() * len(input_gene_ids)
                    total_num += len(input_gene_ids)
        
            # wandb.log(
            #     {
            #         "valid/mse": total_loss / total_num,
            #         "valid/mre": total_error / total_num,
            #         "valid/dab": total_dab / total_num,
            #         "valid/sum_mse_dab": (total_loss + dab_weight * total_dab)
            #         / total_num,
            #         "epoch": epoch,
            #     },
            # )
        
            return total_loss / total_num, total_error / total_num
        
        model = TransformerModel(
            ntoken=len(vocab),
            d_model=model_configs["embsize"],
            nhead=model_configs["nheads"],
            d_hid=model_configs["d_hid"],
            nlayers=model_configs["nlayers"],
            nlayers_cls=model_configs["n_layers_cls"],
            n_cls=1,
            vocab=vocab,
            dropout=0.2,
            pad_token=pad_token,
            pad_value=pad_value,
            do_mvc=GEPC,
            do_dab=True,
            use_batch_labels=True,
            num_batch_labels=num_batch_types,
            domain_spec_batchnorm=DSBN,
            n_input_bins=n_input_bins,
            ecs_threshold=ecs_thres, # Elastic cell similarity objective, 0.0 to 1.0, 0.0 to disable
            explicit_zero_prob=explicit_zero_prob,
            use_fast_transformer=True,
            pre_norm=False,
        )
        load_pretrained(model, torch.load(model_file, map_location=device), verbose=False)
        model.to(device)
        
        criterion = masked_mse_loss
        criterion_dab = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=1e-4, eps=1e-4
        )
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.9)
        scaler = torch.cuda.amp.GradScaler(enabled=True)
        
        best_val_loss = float("inf")
        best_avg_bio = 0.0
        best_model = None
        
        for epoch in range(1, epoches + 1):
            epoch_start_time = time.time()
            train_data_pt, valid_data_pt = prepare_data(sort_seq_batch=per_seq_batch_sample)
            train_loader = prepare_dataloader(
                train_data_pt,
                batch_size=batch_size,
                shuffle=False,
                intra_domain_shuffle=True,
                drop_last=False,
            )
            valid_loader = prepare_dataloader(
                valid_data_pt,
                batch_size=batch_size,
                shuffle=False,
                intra_domain_shuffle=False,
                drop_last=False,
            )
        
            train(
                model,
                loader=train_loader,
            )
            val_loss, val_mre = evaluate(
                model,
                loader=valid_loader,
            )
            elapsed = time.time() - epoch_start_time
            logger.info("-" * 89)
            logger.info(
                f"| end of epoch {epoch:3d} | time: {elapsed:5.2f}s | "
                f"valid loss/mse {val_loss:5.4f} | mre {val_mre:5.4f}"
            )
            logger.info("-" * 89)
        
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model = copy.deepcopy(model)
                best_model_epoch = epoch
                logger.info(f"Best model with score {best_val_loss:5.4f}")
                logger.info(f"Saving model to {save_dir}/scgpt_finetune.{dset}.pt")
                torch.save(best_model.state_dict(), f"{save_dir}/scgpt_finetune.{dset}.pt")
        
            scheduler.step()
        
        ckpt = torch.load(
            f"{save_dir}/scgpt_finetune.{dset}.pt",
            map_location=device
        )
        model.load_state_dict(ckpt)
        model.to(device)
        model.eval()
        
        all_counts = (
            adata.layers['X_binned'].toarray()
            if issparse(adata.layers['X_binned'])
            else adata.layers['X_binned']
        )
        tokenized_all = tokenize_and_pad_batch(
            all_counts,
            gene_ids,
            max_len=max_seq_len,
            vocab=vocab,
            pad_token=pad_token,
            pad_value=pad_value,
            append_cls=True,  # append <cls> token at the beginning
            include_zero_gene=False,
        )
        all_gene_ids, all_values = tokenized_all["genes"], tokenized_all["values"]
        src_key_padding_mask = all_gene_ids.eq(vocab[pad_token])
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
            cell_embeddings = model.encode_batch(
                all_gene_ids,
                all_values.float(),
                src_key_padding_mask=src_key_padding_mask,
                batch_size=64,
                batch_labels=torch.from_numpy(batch_ids).long() if DSBN else None,
                time_step=0,
                return_np=True,
            )
            cell_embeddings = cell_embeddings / np.linalg.norm(
                cell_embeddings, axis=1, keepdims=True
            )
            adata.obsm["scgpt|finetune"] = cell_embeddings
        
        model.cpu()
        best_model.cpu()
        del model, best_model
        gc.collect()
        torch.cuda.empty_cache()
        
        sc.pp.neighbors(adata, use_rep='scgpt|finetune', key_added='neighbor|scgpt|finetune', n_neighbors=20)
        sc.tl.umap(adata, neighbors_key='neighbor|scgpt|finetune', key_added='umap|scgpt|finetune')
        
        np.save(f'{save_dir}/scgpt_finetune.{dset}.emb.npy', adata.obsm['scgpt|finetune'])
        np.save(f'{save_dir}/scgpt_finetune.{dset}.umap.npy', adata.obsm['umap|scgpt|finetune'])
        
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
            neighbors_key=f'neighbor|scgpt|finetune',
        )
        cluster = {'best_resolution':best_resolution, 'got_clusters_lst':got_clusters_lst} 
        with open(f'{save_dir}/scgpt_finetune.{dset}.cluster.pkl', 'wb') as file:
            pickle.dump(cluster, file)
        adata.obs["cluster|finetune"] = got_clusters_lst
        adata.obs[['cluster|finetune']].to_csv(f'{save_dir}/scgpt_finetune.{dset}.cluster.csv')
        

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
        
        
        
        
        