#!/usr/bin/env python

import os
import random
import warnings
warnings.filterwarnings('ignore')
from tqdm.auto import tqdm
from collections import defaultdict

import pandas as pd
import numpy as np
from scipy import sparse as sp
import anndata as ad
import scanpy as sc
import squidpy as sq

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected, remove_self_loops, add_self_loops
from torch_geometric.loader import NeighborLoader
from torch_geometric import seed_everything

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA

import gc
from .model import SPACEX, EarlyStopping
from .utils import create_nbr_matrix, convert2dense


def SPACEX_function(adata,slice_name='batch',k=10,batch_size=4096,seed=3407,GPU=0,epoch=1000,lr=0.003,patience=10,
                    num_heads=6,knn_corrected=True,batch_inference=True,infer_device='cpu',use_MAN=True,
                    outdir='./',save_attn=False,verbose=False):
    """
    SPACEX

    Parameters
    ----------
    adata
        An AnnData Object with spot/cell x gene matrix stored.
    slice_name
        Use this annotation in obs as batches for training model. Default: 'batch'.
    k
        The number cells consider when constructing Spatial Adjacency Matrix. Default: 10.
    batch_size
        Number of samples per batch to load. Default: 5000.
    seed
        Random seed for torch and numpy. Default: 3407.
    GPU
        Index of GPU to use if GPU is available. Default: 0.
    epoch
        Max epochs for training. Default: 1000.
    lr
        Learning rate. Default: 3e-3.
    patience
        Patience in early stopping. Default: 10.
    num_heads
        Number of attention heads. Default: 6.
    knn_corrected
        If True, use batch balance KNN when constructing Neighboring Adjacency Matrix. Default: True.
    batch_inference
        If True, inference for each batch. Default: True.
    infer_device
        The device for model inference. Default: 'cpu'.
    outdir
        Output directory. Default: '.'.
    save_attn
        Save attention weights, True or False. Default: False.
    verbose
        Verbosity. Default: False.

    Returns
    -------
    adata with the low-dimensional representation of the data stored at adata.obsm['latent'], and its neighborhood graph.
    The output folder contains:
    adata.h5ad
        The AnnData Object with the low-dimensional representation of the data stored at adata.obsm['latent'].
    checkpoint
        model.pt contains the variables of the model.
    """

    seed_everything(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

    os.makedirs(outdir, exist_ok=True)

    # Data preprocessing
    print('Construct Graph')
    adata_batch_list = []
    batches=np.unique(adata.obs[slice_name])
    n_neighbors=k
    spatial_key = "spatial"
    adj_key = "spatial_connectivities"

    for batch in batches:
        print(f"Processing batch {batch}...")
        adata_batch = adata[adata.obs[slice_name]==batch]

        print("Computing spatial neighborhood graph...\n")
        # Compute (separate) spatial neighborhood graphs
        sq.gr.spatial_neighbors(adata_batch,
                                coord_type="generic",
                                spatial_key=spatial_key,
                                n_neighs=n_neighbors)

        # Make adjacency matrix symmetric
        adata_batch.obsp[adj_key] = (
            adata_batch.obsp[adj_key].maximum(
                adata_batch.obsp[adj_key].T))
        adata_batch_list.append(adata_batch)
    adata = ad.concat(adata_batch_list, join="inner")

    # Combine spatial neighborhood graphs as disconnected components
    batch_connectivities = []
    len_before_batch = 0
    for i in range(len(adata_batch_list)):
        if i == 0: # first batch
            after_batch_connectivities_extension = sp.csr_matrix(
                (adata_batch_list[0].shape[0],
                 (adata.shape[0] -
                  adata_batch_list[0].shape[0])))
            batch_connectivities.append(sp.hstack(
                (adata_batch_list[0].obsp[adj_key],
                 after_batch_connectivities_extension)))
        elif i == (len(adata_batch_list) - 1): # last batch
            before_batch_connectivities_extension = sp.csr_matrix(
                (adata_batch_list[i].shape[0],
                 (adata.shape[0] -
                  adata_batch_list[i].shape[0])))
            batch_connectivities.append(sp.hstack(
                (before_batch_connectivities_extension,
                 adata_batch_list[i].obsp[adj_key])))
        else: # middle batches
            before_batch_connectivities_extension = sp.csr_matrix(
                (adata_batch_list[i].shape[0], len_before_batch))
            after_batch_connectivities_extension = sp.csr_matrix(
                (adata_batch_list[i].shape[0],
                 (adata.shape[0] -
                  adata_batch_list[i].shape[0] -
                  len_before_batch)))
            batch_connectivities.append(sp.hstack(
                (before_batch_connectivities_extension,
                 adata_batch_list[i].obsp[adj_key],
                 after_batch_connectivities_extension)))
        len_before_batch += adata_batch_list[i].shape[0]
    adata.obsp[adj_key] = sp.vstack(batch_connectivities)

    n = adata.shape[0]
    A = adata.obsp['spatial_connectivities'].copy()
    features = convert2dense(adata.X).copy()

    # Neighbor gene expression
    graph_dict = {"uniform": {"weights": {0: A}}}
    nbr_matrices = create_nbr_matrix(adata, graph_dict)
    df_env = pd.DataFrame(nbr_matrices[0] / n_neighbors, index=adata.obs_names,
                          columns=adata.var_names)
    env_feat=torch.tensor(np.nan_to_num(df_env.values.astype('float32')), dtype=torch.float)


    # batch balance knn
    if df_env.shape[1]<50:
        train_neighbors = NearestNeighbors(n_neighbors= 30+1, metric='euclidean').fit(np.nan_to_num(df_env.values.astype('float32')))
        _, idx = train_neighbors.kneighbors(np.nan_to_num(df_env.values.astype('float32')))
        adj = train_neighbors.kneighbors_graph(np.nan_to_num(df_env.values.astype('float32')))
        # adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    else:
        if knn_corrected:
            pca_model = PCA(n_components=30, random_state=seed)
            pca_matrix = pca_model.fit_transform(df_env.values.astype('float32'))
            batch_list = adata.obs['batch'].values
            #call BBKNN proper, telling it to use scanpy logging for its internal things
            import bbknn.matrix
            distances, connectivities, parameters = bbknn.matrix.bbknn(pca_matrix, batch_list)
            adj=connectivities.copy()
        else:
            pca_model = PCA(n_components=30, random_state=seed)
            decomposed_x = pca_model.fit_transform(df_env.values.astype('float32'))
            train_neighbors = NearestNeighbors(n_neighbors= 30+1,metric='euclidean').fit(np.nan_to_num(decomposed_x.astype('float32')))
            _, idx = train_neighbors.kneighbors(np.nan_to_num(decomposed_x.astype('float32')))
            adj = train_neighbors.kneighbors_graph(np.nan_to_num(decomposed_x.astype('float32')))

    if use_MAN:
        A = A+adj
    A[A>1]=1
    edge_index = torch.tensor(A.nonzero(), dtype=torch.long)
    node_feat = torch.tensor(features, dtype=torch.float)
    num_nodes = node_feat.shape[0]


    ### Basic information of datasets ###
    n = num_nodes
    e = edge_index.shape[1]
    d = node_feat.shape[1]
    print(f"num nodes {n} | num edge {e} | num node feats {d}")

    edge_index = to_undirected(edge_index)
    edge_index, _ = remove_self_loops(edge_index)
    edge_index, _ = add_self_loops(edge_index, num_nodes=n)
    edge_index, x, env = edge_index, node_feat,env_feat
    edge_index=edge_index.to(torch.long)


    # prepare training data

    le=LabelEncoder()
    le.fit(adata.obs.batch.cat.categories)
    y=le.transform(adata.obs['batch'])
    y=torch.tensor(y).long()

    data_obj = Data(edge_index=edge_index, x=x)
    data_obj.num_nodes = x.shape[0]
    data_obj.n_id = torch.arange(data_obj.num_nodes)
    data_obj.domain = y
    data_obj.train_mask = data_obj.val_mask = data_obj.test_mask = data_obj.y = None
    num_features = data_obj.num_features


    ### Load method ###
    device = torch.device("cuda:" + str(GPU)) if torch.cuda.is_available() else torch.device("cpu")
    model=SPACEX(num_features,num_heads, [['fc', d, len(adata.obs.batch.cat.categories), 'relu']]).to(device)

    model.train()
    print(model)
    print('Train SPACEX model')

    ### Loss function ###
    criterion = nn.MSELoss()
    # criterion = nn.BCELoss()

    early_stopping = EarlyStopping(patience=patience, checkpoint_file=os.path.join(outdir,'model.pt'))

    ### Training loop ###
    optimizer = torch.optim.Adam(
        [{'params': model.params1, 'weight_decay': 1e-4},
         {'params': model.params2, 'weight_decay': 1e-4}],
        lr=lr)

    # train_loader = NeighborLoader(data_obj,num_neighbors=[10,10],batch_size=batch_size,shuffle=True,
    #                               num_workers=12,persistent_workers=True)
    train_loader = NeighborLoader(data_obj,num_neighbors=[20],batch_size=batch_size,shuffle=True)

    for epoch in tqdm(range(0, epoch+1)):
        model.to(device)
        model.train()

        epoch_loss = defaultdict(float)

        for batch in train_loader:
            x_i = batch.x.to(device)
            edge_index_i = batch.edge_index.to(device)
            # y_i = y[batch.n_id].to(device)
            y_i = batch.domain.to(device)

            optimizer.zero_grad()
            z_i,_,out_i = model(x_i, edge_index_i,y_i)

            graph_loss = model.graph_loss(z_i, edge_index_i)
            recon_loss = criterion(out_i, x_i)

            alpha=0.1
            loss = {'recon_loss':20*(1-alpha)*recon_loss,'graph_loss':alpha*graph_loss}
            sum(loss.values()).backward()
            optimizer.step()
            for k,v in loss.items():
                epoch_loss[k] += loss[k].item()

        if verbose:
                if epoch%5==0:
                    print(f'Epoch: {epoch:02d}, 'f'Loss: {sum(epoch_loss.values()):.4f}')


        epoch_loss = {k:v/(i+1) for k, v in epoch_loss.items()}
        early_stopping(sum(epoch_loss.values()), model)
        if early_stopping.early_stop:
            print('EarlyStopping: run {} iteration'.format(epoch))
            break


    if batch_inference:
        if infer_device=='cpu':
            device='cpu'

        # Load model
        model=SPACEX(num_features,num_heads, [['fc', d, len(adata.obs.batch.cat.categories), 'relu']]).to(device)
        pretrained_dict = torch.load(os.path.join(outdir,'model.pt'), map_location=lambda storage, loc: storage)
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        model = model.eval()

        embedding=pd.DataFrame(index=adata.obs.index,columns=['latent_'+str(i) for i in range(10)])
        for batch in batches:
            edge_index = torch.tensor(adata[adata.obs.batch==batch].obsp['spatial_connectivities'].nonzero(), dtype=torch.long)
            x = torch.tensor(convert2dense(adata[adata.obs.batch==batch].X), dtype=torch.float)
            y = torch.tensor(le.transform(adata[adata.obs.batch==batch].obs['batch'])).long()
            z, attn_w, x = model(x.to(device), edge_index.to(device),y.to(device))
            embedding.loc[adata[adata.obs.batch==batch].obs.index]=z.cpu().detach().numpy()

            # Save attention weights
            if save_attn:
                for i in range(3):
                    edge_index, attention_weights = attn_w[i]
                    edge_index, attention_weights = edge_index.detach().cpu(), attention_weights.detach().cpu()

                    layer_filename = f'GAT_Layer_{i+1}_{batch}_edge_index.pt'
                    edges_filepath = os.path.join(outdir, layer_filename)
                    layer_filename = f'GAT_Layer_{i+1}_{batch}_attention_weights.pt'
                    attn_w_filepath = os.path.join(outdir, layer_filename)

                    torch.save(edge_index, edges_filepath)
                    torch.save(attention_weights, attn_w_filepath)
            del x
            del y
            del z
            del attn_w
            del edge_index
            torch.cuda.empty_cache()
            gc.collect()
        adata.obsm['latent']=embedding.loc[adata.obs.index].values.astype(float)
        sc.pp.neighbors(adata, n_neighbors=20, n_pcs=10,use_rep='latent',random_state=42,key_added='SPACE')
    else:
        if infer_device=='cpu':
            device='cpu'

        # Load model
        model=SPACEX(num_features,num_heads, [['fc', d, len(adata.obs.batch.cat.categories), 'relu']]).to(device)
        pretrained_dict = torch.load(os.path.join(outdir,'model.pt'), map_location=lambda storage, loc: storage)
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        model = model.eval()

        z, attn_w, x = model(x.to(device), edge_index.to(device),y.to(device))
        adata.obsm['latent']=z.cpu().detach().numpy().copy()
        sc.pp.neighbors(adata, n_neighbors=20, n_pcs=10,use_rep='latent',random_state=42,key_added='SPACE')

        # Save attention weights
        if save_attn:
            for i in range(3):
                edge_index, attention_weights = attn_w[i]
                edge_index, attention_weights = edge_index.detach().cpu(), attention_weights.detach().cpu()

                layer_filename = f'GAT_Layer_{i+1}_edge_index.pt'
                edges_filepath = os.path.join(outdir, layer_filename)
                layer_filename = f'GAT_Layer_{i+1}_attention_weights.pt'
                attn_w_filepath = os.path.join(outdir, layer_filename)

                torch.save(edge_index, edges_filepath)
                torch.save(attention_weights, attn_w_filepath)

    #Output
    adata.write(os.path.join(outdir,'adata.h5ad'))

    return adata
