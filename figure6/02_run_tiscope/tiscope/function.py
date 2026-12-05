#!/usr/bin/env python

import os
import random
import sys
from collections import defaultdict
from itertools import combinations

import anndata as ad
import bbknn.matrix
import numpy as np
import pandas as pd
import scanpy as sc
import squidpy as sq
import torch
import torch.nn as nn
from scipy import sparse as sp
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
from torch_geometric import seed_everything
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.utils import add_self_loops, remove_self_loops, to_undirected
from tqdm.auto import tqdm

# from .layer import
from .model import TISCOPE, EarlyStopping
from .utils import compute_neighbor_average

_DEBUG = True

if _DEBUG:

    def print(*args, **kwargs):
        """Debug print function."""
        __builtins__["print"](*args, **kwargs)
        sys.stdout.flush()


def load_feature_masks(batch_features, var_names):
    # load batch-specific feature masks
    batch_masks = {}
    for batch, features in batch_features.items():
        mask = np.isin(var_names, features)
        batch_masks[batch] = torch.tensor(mask, dtype=torch.int, requires_grad=False)
    return batch_masks


def apply_intra_mask(adj, batch_list):
    """
    直接在原始稀疏矩阵 adj 上清除 inter-batch 连接。
    """
    batch_list = np.asarray(batch_list).ravel()
    unique_batches = np.unique(batch_list)
    keep_rows, keep_cols, keep_data = [], [], []

    adj = adj.tocoo()
    for b in unique_batches:
        idx = np.where(batch_list == b)[0]
        idx_set = set(idx)
        mask = np.array([r in idx_set and c in idx_set for r, c in zip(adj.row, adj.col)])
        keep_rows.append(adj.row[mask])
        keep_cols.append(adj.col[mask])
        keep_data.append(adj.data[mask])

    rows = np.concatenate(keep_rows)
    cols = np.concatenate(keep_cols)
    data = np.concatenate(keep_data)
    return sp.csr_matrix((data, (rows, cols)), shape=adj.shape)


def apply_inter_mask(adj, batch_list):
    """
    保留稀疏矩阵 adj 中仅属于不同 batch 的边（inter-slice connections）。
    """
    batch_list = np.asarray(batch_list).ravel()
    assert adj.shape[0] == adj.shape[1] == len(batch_list), "adj 与 batch_list 维度不一致"

    # 转为 COO 格式便于逐边过滤
    adj = adj.tocoo()

    # 找出跨 batch 的边
    inter_mask = batch_list[adj.row] != batch_list[adj.col]

    # 只保留 inter-batch 边
    adj_inter = sp.csr_matrix((adj.data[inter_mask], (adj.row[inter_mask], adj.col[inter_mask])), shape=adj.shape)
    return adj_inter


def TISCOPE_integration(
    adata,
    batch_masks=None,
    add_feature_mask=False,
    add_mask_noise=False,
    graph_cache_path=None,
    make_graph_only=False,
    bbknn_kwargs=None,
    slice_name="batch",
    batch_name="batch",
    k=10,
    batch_size=4096,
    seed=3407,
    GPU=0,
    epoch=1000,
    lr=0.003,
    patience=10,
    num_heads=6,
    knn_corrected=True,
    slice_inference=True,
    infer_device="cpu",
    alpha=0.1,
    outdir="./",
    verbose=False,
    do_compute_umap=True,
):
    """
    TISCOPE:

    This function performs integrative analysis of spatial omics data.

    Parameters
    ----------
    adata : anndata.AnnData
        An AnnData object containing spot/cell x gene expression matrix.
    slice_name : str, optional
        Column name in adata.obs that identifies different tissue slices/batches for training.
        Default: 'batch'
    batch_name : str, optional
        Column name in adata.obs that identifies biological batches. Default: 'batch'
    k : int, optional
        Number of nearest neighbors for constructing spatial adjacency matrix. Default: 10
    batch_size : int, optional
        Number of samples per batch during training. Default: 4096
    seed : int, optional
        Random seed for reproducibility. Default: 3407
    GPU : int, optional
        GPU device index to use (if available). Default: 0
    epoch : int, optional
        Maximum number of training epochs. Default: 1000
    lr : float, optional
        Learning rate for optimizer. Default: 0.003
    patience : int, optional
        Patience for early stopping. Default: 10
    num_heads : int, optional
        Number of attention heads in the model. Default: 6
    knn_corrected : bool, optional
        Whether to use batch-balanced KNN for neighborhood graph construction. Default: True
    slice_inference : bool, optional
        Whether to perform inference separately for each slice. Default: True
    infer_device : str, optional
        Device to use for model inference ('cpu' or 'cuda'). Default: 'cpu'
    outdir : str, optional
        Output directory for results. Default: './'
    verbose : bool, optional
        Whether to print detailed progress information. Default: False

    Returns
    -------
    adata : anndata.AnnData
        Updated AnnData object with low-dimensional representations stored in adata.obsm['latent'],
        and computed neighbors and UMAP embeddings.

    Output Files
    ------------
    {outdir}/adata.h5ad
        AnnData object containing the analysis results.
    {outdir}/model.pt
        Trained model checkpoint.
    """
    if add_feature_mask or add_mask_noise:
        raise NotImplementedError("add_feature_mask and add_mask_noise are not supported in this version.")

    if batch_masks is None and add_feature_mask:
        raise ValueError("add_feature_mask is set to True but no batch_masks provided.")

    if not knn_corrected:
        raise ValueError("knn_corrected must be True for TISCOPE integration.")

    if bbknn_kwargs is None:
        bbknn_kwargs = {}

    # Set random seeds for reproducibility
    seed_everything(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

    device = torch.device(f"cuda:{GPU}") if torch.cuda.is_available() else torch.device("cpu")

    # Prepare training data with domain labels
    le = LabelEncoder()
    le.fit(adata.obs[batch_name].cat.categories)
    y = le.transform(adata.obs[batch_name])
    y = torch.tensor(y).long()
    transformed_batch_masks = None
    if batch_masks is not None:
        print("Using provided batch-specific feature masks.")
        # build a dense mask matrix of shape (num_domains, num_features) on device for fast indexing
        num_domains = len(le.classes_)
        transformed_batch_masks = torch.zeros((num_domains, adata.shape[1]), dtype=torch.int, device=device, requires_grad=False)
        for batch, mask in batch_masks.items():
            if batch not in le.classes_:
                print(f"Info: batch '{batch}' not found in adata.obs['{batch_name}']. Skipping its feature mask.")
                continue
            idx = le.transform([batch])[0]
            transformed_batch_masks[idx] = mask.to(device).int().float()

    # Step 1: Graph Construction
    print("Constructing spatial graph...")
    adata_batch_list = []
    adata_batch_obs_list = []
    slices = np.unique(adata.obs[slice_name])
    # batches = np.unique(adata.obs[batch_name])
    n_neighbors = k
    spatial_key = "spatial"
    adj_key = "spatial_connectivities"

    # Process each slice separately to construct spatial graphs
    if len(slices) > 1:
        for i, s in enumerate(slices):
            print(f"Processing slice {s} ({i + 1}/{len(slices)})...")
            adata_batch = adata[adata.obs[slice_name] == s]

            # Compute spatial neighborhood graph using SquidPy
            print("Computing spatial neighborhood graph...")
            sq.gr.spatial_neighbors(adata_batch, coord_type="generic", spatial_key=spatial_key, n_neighs=n_neighbors)

            # Ensure adjacency matrix is symmetric
            adata_batch.obsp[adj_key] = adata_batch.obsp[adj_key].maximum(adata_batch.obsp[adj_key].T)
            adata_batch_list.append(adata_batch)
            adata_batch_obs_list.extend(adata_batch.obs_names.tolist())
        adata = adata[adata_batch_obs_list]
    else:
        # Single slice case
        adata_batch = adata.copy()
        print("Computing spatial neighborhood graph...")
        sq.gr.spatial_neighbors(adata_batch, coord_type="generic", spatial_key=spatial_key, n_neighs=n_neighbors)

        # Ensure adjacency matrix is symmetric
        adata_batch.obsp[adj_key] = adata_batch.obsp[adj_key].maximum(adata_batch.obsp[adj_key].T)
        adata_batch_list.append(adata_batch)

    # Combine spatial graphs from all slices as disconnected components
    batch_connectivities = []
    len_before_batch = 0

    for i in range(len(adata_batch_list)):
        if i == 0:  # First batch
            after_batch_connectivities_extension = sp.csr_matrix(
                (adata_batch_list[0].shape[0], (adata.shape[0] - adata_batch_list[0].shape[0]))
            )
            batch_connectivities.append(sp.hstack((adata_batch_list[0].obsp[adj_key], after_batch_connectivities_extension)))
        elif i == (len(adata_batch_list) - 1):  # Last batch
            before_batch_connectivities_extension = sp.csr_matrix(
                (adata_batch_list[i].shape[0], (adata.shape[0] - adata_batch_list[i].shape[0]))
            )
            batch_connectivities.append(sp.hstack((before_batch_connectivities_extension, adata_batch_list[i].obsp[adj_key])))
        else:  # Middle batches
            before_batch_connectivities_extension = sp.csr_matrix((adata_batch_list[i].shape[0], len_before_batch))
            after_batch_connectivities_extension = sp.csr_matrix(
                (adata_batch_list[i].shape[0], (adata.shape[0] - adata_batch_list[i].shape[0] - len_before_batch))
            )
            batch_connectivities.append(
                sp.hstack((before_batch_connectivities_extension, adata_batch_list[i].obsp[adj_key], after_batch_connectivities_extension))
            )
        len_before_batch += adata_batch_list[i].shape[0]

    adata.obsp[adj_key] = sp.vstack(batch_connectivities)

    # Extract features and adjacency matrix
    A = adata.obsp["spatial_connectivities"]

    if graph_cache_path is not None and os.path.exists(graph_cache_path):
        print(f"Loading cached combined graph from {graph_cache_path}...")
        A = sp.load_npz(graph_cache_path)
    else:
        # Step 2: Compute neighborhood gene expression profiles
        print("Computing neighborhood molecular profiles...")
        batch_list = np.asarray(adata.obs[batch_name].values).ravel()
        unique_batches = np.unique(batch_list)
        neighbor_avgs = {}
        with tqdm(unique_batches, desc="Batch-wise neighbor averaging") as tq:
            for batch in tq:
                tq.set_postfix(batch=batch)
                # 1. Subsetting Indices and Features (Remains Sparse)
                batch_idx = np.isin(batch_list, [batch])
                batch_X = adata.X[batch_idx]

                # 2. Subsetting Adjacency Matrix (A_X is CSR)
                A_X = A[batch_idx][:, batch_idx]

                # Calculate row sums (degrees)
                row_sums = A_X.sum(axis=1).A1  # Convert to 1D array

                # Calculate inverse degrees, safely handling zero sums
                inv_row_sums = 1.0 / np.maximum(row_sums, 1e-12)

                # Create diagonal matrix D_inv and normalize A_X
                D_inv = sp.diags(inv_row_sums)
                A_X_normalized = D_inv @ A_X  # Normalized A_X is now a CSR matrix

                # 3. Sparse Matrix Multiplication
                # Performs aggregation (average) and keeps the result sparse
                batch_neighbor_avg = A_X_normalized @ batch_X

                neighbor_avgs[batch] = batch_neighbor_avg

        # Step 3: Construct KNN graph for biological neighborhood
        print(" -> Computing intra-slice connectivities...")
        adj_intra = sp.csr_matrix((len(batch_list), len(batch_list)))
        with tqdm(unique_batches, desc="Intra-slice KNN") as tq:
            for batch in tq:
                tq.set_postfix(batch=batch)
                sample_mask = np.isin(batch_list, [batch])
                batch_neighbor_avg = neighbor_avgs[batch]
                if transformed_batch_masks is not None:
                    feature_mask = transformed_batch_masks[le.transform([batch])[0]].cpu().numpy().astype(bool)
                    batch_neighbor_avg = batch_neighbor_avg[:, feature_mask].toarray()

                # Dimensionality reduction
                if batch_neighbor_avg.shape[1] < 31:
                    env_mat = batch_neighbor_avg.astype("float32")
                else:
                    pca_model = PCA(n_components=30, random_state=seed)
                    env_mat = pca_model.fit_transform(batch_neighbor_avg.astype("float32"))

                # Run KNN
                nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm="auto").fit(env_mat)
                distances, indices = nbrs.kneighbors(env_mat)

                # Build adjacency matrix
                row_idx = np.where(sample_mask)[0]
                rows, cols, data = [], [], []
                for i in range(env_mat.shape[0]):
                    for j in range(1, k + 1):  # skip self-loop
                        rows.append(row_idx[i])
                        cols.append(row_idx[indices[i, j]])
                        data.append(1)

                batch_adj_intra = sp.csr_matrix((data, (rows, cols)), shape=(len(batch_list), len(batch_list)))
                adj_intra += batch_adj_intra
        # stats:
        n_intra = adj_intra.shape[0]
        e_intra = adj_intra.nnz // 2
        print(f"  Intra-slice graph stats - Nodes: {n_intra} | Edges: {e_intra}")
        # get inter-slice connectivities
        print(" -> Computing inter-slice connectivities by pairwise BBKNN...")
        batch_categories = np.unique(batch_list)
        batch_pairs = list(combinations(batch_categories, 2))

        # 存储所有局部块的坐标和值
        rows_all, cols_all, data_all = [], [], []
        with tqdm(batch_pairs, desc="Inter-slice BBKNN") as tq:
            for b1, b2 in tq:
                tq.set_postfix(pair=f"{b1}-{b2}")
                sample_mask = np.isin(batch_list, [b1, b2])
                pair_batch_list = batch_list[sample_mask]

                feature_mask1 = transformed_batch_masks[le.transform([b1])[0]].cpu().numpy().astype(bool)
                feature_mask2 = transformed_batch_masks[le.transform([b2])[0]].cpu().numpy().astype(bool)
                feature_mask = feature_mask1 & feature_mask2

                pair_neighbor_avg = np.vstack([neighbor_avgs[b1][:, feature_mask].toarray(), neighbor_avgs[b2][:, feature_mask].toarray()])

                if pair_neighbor_avg.shape[1] < 10:
                    print(f"⚠️ Warning: too few shared features ({pair_neighbor_avg.shape[1]}) between {b1} & {b2}, skipping.")
                    continue

                # 降维
                if pair_neighbor_avg.shape[1] < 31:
                    env_mat = pair_neighbor_avg.astype("float32")
                else:
                    pca_model = PCA(n_components=30, random_state=seed)
                    env_mat = pca_model.fit_transform(pair_neighbor_avg.astype("float32"))

                # 运行 BBKNN
                distances, connectivities, parameters = bbknn.matrix.bbknn(env_mat, pair_batch_list, **bbknn_kwargs)
                pair_adj_inter: sp.csr_matrix = connectivities.copy()

                # 保留 inter-slice edges
                # inter_mask = sp.csr_matrix((pair_batch_list[:, None] != pair_batch_list[None, :]))
                # pair_adj_inter = pair_adj_inter.multiply(inter_mask)
                pair_adj_inter = apply_inter_mask(pair_adj_inter, pair_batch_list)

                # 将 pair_adj_inter 的局部坐标映射到全局索引
                global_idx = np.where(sample_mask)[0]
                row_idx, col_idx = pair_adj_inter.nonzero()
                rows_all.append(global_idx[row_idx])
                cols_all.append(global_idx[col_idx])
                data_all.append(pair_adj_inter.data)
                # stats:
                n_pair = pair_adj_inter.shape[0]
                e_pair = pair_adj_inter.nnz // 2
                print(f"  Pair {b1}-{b2} graph stats - Nodes: {n_pair} | Edges: {e_pair}")

        # 拼接所有块
        if len(data_all) == 0:
            return sp.csr_matrix((len(batch_list), len(batch_list)))

        rows = np.concatenate(rows_all)
        cols = np.concatenate(cols_all)
        data = np.concatenate(data_all)

        adj_inter = sp.csr_matrix((data, (rows, cols)), shape=(len(batch_list), len(batch_list)))
        total_e_inter = adj_inter.nnz // 2
        print(f"  Total inter-slice graph stats - Nodes: {len(batch_list)} | Edges: {total_e_inter}")

        # Combine spatial and biological adjacency matrices
        A = A + adj_intra + adj_inter
        A[A > 1] = 1  # Binarize combined adjacency
        if graph_cache_path is not None:
            print(f"Caching combined graph to {graph_cache_path}...")
            os.makedirs(os.path.dirname(graph_cache_path), exist_ok=True)
            sp.save_npz(graph_cache_path, A)

    if make_graph_only:
        print("make_graph_only is set to True. Returning the constructed graph only.")
        return A

    # Convert to PyTorch Geometric format
    edge_index = torch.tensor(A.nonzero(), dtype=torch.long)
    node_feat = torch.tensor(adata.X.toarray(), dtype=torch.float)
    num_nodes = node_feat.shape[0]

    # Dataset statistics
    n = num_nodes
    e = edge_index.shape[1]
    d = node_feat.shape[1]
    print(f"Dataset stats - Nodes: {n} | Edges: {e} | Features: {d}")

    # Preprocess graph for undirected, no self-loops
    edge_index = to_undirected(edge_index)
    edge_index, _ = remove_self_loops(edge_index)
    edge_index, _ = add_self_loops(edge_index, num_nodes=n)
    edge_index = edge_index.to(torch.long)

    # Create PyTorch Geometric data object
    data_obj = Data(edge_index=edge_index, x=node_feat)
    data_obj.num_nodes = node_feat.shape[0]
    data_obj.n_id = torch.arange(data_obj.num_nodes)
    data_obj.domain = y
    data_obj.train_mask = data_obj.val_mask = data_obj.test_mask = data_obj.y = None
    num_features = data_obj.num_features

    # Step 4: Model initialization
    model = TISCOPE(
        num_features,
        num_heads,
        [["fc", d, len(adata.obs[batch_name].cat.categories), "relu"]],
        add_feature_mask=add_feature_mask,
    ).to(device)

    model.train()
    print("Model architecture:")
    print(model)
    print("Starting TISCOPE training...")

    # Create output directory
    os.makedirs(outdir, exist_ok=True)

    # Loss function and early stopping
    criterion = nn.MSELoss()
    early_stopping = EarlyStopping(patience=patience, checkpoint_file=os.path.join(outdir, "model.pt"))

    # Optimizer with different weight decay for different parameter groups
    optimizer = torch.optim.Adam([{"params": model.params1, "weight_decay": 1e-4}, {"params": model.params2, "weight_decay": 1e-4}], lr=lr)

    # Data loader for neighborhood sampling
    train_loader = NeighborLoader(data_obj, num_neighbors=[20], batch_size=batch_size, shuffle=True)

    # Step 5: Training loop
    for epoch in tqdm(range(0, epoch + 1)):
        model.to(device)
        model.train()

        epoch_loss = defaultdict(float)

        for batch in train_loader:
            x_i = batch.x.to(device)
            edge_index_i = batch.edge_index.to(device)
            y_i = batch.domain.to(device)
            batch_mask_matrix = None
            if transformed_batch_masks is not None:
                batch_mask_matrix = transformed_batch_masks[y_i]
            optimizer.zero_grad()
            if add_mask_noise:
                noise_level = 0.1
                # add gaussian noise to the masked features during training
                noise = torch.randn_like(x_i, requires_grad=False) * noise_level
                noise = noise * batch_mask_matrix
                x_i_input = x_i + noise
            else:
                x_i_input = x_i
            if add_feature_mask:
                x_i_input = torch.cat([x_i_input, batch_mask_matrix], dim=1)
            else:
                x_i_input = x_i_input
            z_i, _, out_i = model(x_i_input, edge_index_i, y_i)

            # Compute losses
            graph_loss = model.graph_loss(z_i, edge_index_i)
            if transformed_batch_masks is not None:
                recon_loss = criterion(out_i * batch_mask_matrix, x_i * batch_mask_matrix)
            else:
                recon_loss = criterion(out_i, x_i)

            # Combined loss with weighting
            loss = {"recon_loss": 20 * (1 - alpha) * recon_loss, "graph_loss": alpha * graph_loss}

            sum(loss.values()).backward()
            optimizer.step()

            # Accumulate losses for logging
            for k, v in loss.items():
                epoch_loss[k] += loss[k].item()

        # Logging
        if verbose and epoch % 5 == 0:
            print(f"Epoch: {epoch:02d}, Loss: {sum(epoch_loss.values()):.4f}")

        # Early stopping check
        epoch_loss = {k: v / len(train_loader) for k, v in epoch_loss.items()}
        early_stopping(sum(epoch_loss.values()), model)
        if early_stopping.early_stop:
            print(f"Early stopping triggered at epoch {epoch}")
            break

    # Step 6: Inference
    print("Performing inference...")
    if slice_inference:
        if infer_device == "cpu":
            device = "cpu"

        # Load trained model
        model = TISCOPE(
            num_features,
            num_heads,
            [["fc", d, len(adata.obs[batch_name].cat.categories), "relu"]],
            add_feature_mask=add_feature_mask,
        ).to(device)
        pretrained_dict = torch.load(os.path.join(outdir, "model.pt"), map_location=lambda storage, loc: storage)
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        model.eval()

        # Inference per slice to save memory
        embedding = pd.DataFrame(index=adata.obs.index, columns=[f"latent_{i}" for i in range(10)])
        for s in slices:
            slice_data = adata[adata.obs[slice_name] == s]
            edge_index = torch.tensor(slice_data.obsp["spatial_connectivities"].nonzero(), dtype=torch.long)
            x = torch.tensor(slice_data.X.toarray(), dtype=torch.float)
            y = torch.tensor(le.transform(slice_data.obs[slice_name])).long()

            if add_feature_mask:
                batch_mask_matrix = transformed_batch_masks[y].int().float()
                x_input = torch.cat([x, batch_mask_matrix.cpu()], dim=1)
            else:
                x_input = x

            with torch.no_grad():
                z, _, _ = model(x_input.to(device), edge_index.to(device), y.to(device))

            embedding.loc[slice_data.obs.index] = z.cpu().numpy()

            # Clean up to free memory
            del x, y, z, edge_index
            torch.cuda.empty_cache()

        adata.obsm["latent"] = embedding.loc[adata.obs.index].values.astype(float)
    else:
        # Whole dataset inference
        if infer_device == "cpu":
            device = "cpu"

        # Load trained model
        model = TISCOPE(num_features, num_heads, [["fc", d, len(adata.obs[batch_name].cat.categories), "relu"]]).to(device)
        pretrained_dict = torch.load(os.path.join(outdir, "model.pt"), map_location=lambda storage, loc: storage)
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        model.eval()

        with torch.no_grad():
            z, _, _ = model(node_feat.to(device), edge_index.to(device), y.to(device))
        adata.obsm["latent"] = z.cpu().numpy().copy()

    # Save results
    output_path = os.path.join(outdir, "adata.h5ad")
    adata.write(output_path)
    print(f"Results saved to {output_path}")

    # Step 7: Post-processing (neighbors and UMAP)
    if do_compute_umap:
        print("Computing neighbors and UMAP...")
        sc.pp.neighbors(adata, n_neighbors=20, n_pcs=10, use_rep="latent", random_state=42, key_added="SPACE")
        sc.tl.umap(adata, random_state=42, neighbors_key="SPACE")

    # Save results
    output_path = os.path.join(outdir, "adata.h5ad")
    adata.write(output_path)
    print(f"Results saved to {output_path}")

    return adata


def TISCOPE_projection(
    adata,
    adata_ref,
    slice_name="batch",
    batch_name="batch",
    k=10,
    seed=3407,
    GPU=0,
    num_heads=6,
    knn_corrected=True,
    slice_inference=True,
    infer_device="cpu",
    model_path="./",
    outdir="./",
    outfile="adata_projection.h5ad",
    verbose=False,
):
    """
    Project new data using a pre-trained TISCOPE model.

    This function projects new spatial omics data into the latent space
    learned by a pre-trained TISCOPE model, enabling integration with reference data.

    Parameters
    ----------
    adata : anndata.AnnData
        New AnnData object to be projected (query data).
    adata_ref : anndata.AnnData
        Reference AnnData object used for training the model.
    slice_name : str, optional
        Column name identifying tissue slices. Default: 'batch'
    batch_name : str, optional
        Column name identifying biological batches. Default: 'batch'
    k : int, optional
        Number of nearest neighbors for spatial graph. Default: 10
    seed : int, optional
        Random seed for reproducibility. Default: 3407
    GPU : int, optional
        GPU device index. Default: 0
    num_heads : int, optional
        Number of attention heads. Default: 6
    knn_corrected : bool, optional
        Use batch-balanced KNN. Default: True
    slice_inference : bool, optional
        Perform inference per slice. Default: True
    infer_device : str, optional
        Device for inference. Default: 'cpu'
    model_path : str, optional
        Pre-trained model directory. Default: './'
    outdir : str, optional
        Output directory. Default: './'
    outfile : str, optional
        Output filename. Default: 'adata_projection.h5ad'
    verbose : bool, optional
        Print verbose output. Default: False

    Returns
    -------
    adata : anndata.AnnData
        Combined AnnData object with reference and query data projected into shared latent space.
    """
    # Set random seeds for reproducibility
    seed_everything(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

    os.makedirs(outdir, exist_ok=True)

    # Ensure query data has same genes as reference
    adata = adata[:, adata_ref.var.index]

    # Graph construction (same as SPACEX_function)
    print("Constructing graph for projection...")
    adata_batch_list = []
    adata_batch_obs_list = []
    slices = np.unique(adata.obs[slice_name])
    # batches = np.unique(adata.obs[batch_name])
    n_neighbors = k
    spatial_key = "spatial"
    adj_key = "spatial_connectivities"

    # Process each slice
    tq = tqdm(slices, desc="Slice-wise graph construction")
    for s in tq:
        tq.set_postfix(slice=s)
        adata_batch = adata[adata.obs[slice_name] == s]

        print("Computing spatial neighborhood graph...")
        sq.gr.spatial_neighbors(adata_batch, coord_type="generic", spatial_key=spatial_key, n_neighs=n_neighbors)

        # Ensure symmetric adjacency
        adata_batch.obsp[adj_key] = adata_batch.obsp[adj_key].maximum(adata_batch.obsp[adj_key].T)
        adata_batch_list.append(adata_batch)
        adata_batch_obs_list.extend(adata_batch.obs_names.tolist())
    tq.close()

    adata = adata[adata_batch_obs_list]

    # Combine graphs from all slices
    batch_connectivities = []
    len_before_batch = 0

    for i in range(len(adata_batch_list)):
        if i == 0:  # First batch
            after_batch_extension = sp.csr_matrix((adata_batch_list[0].shape[0], (adata.shape[0] - adata_batch_list[0].shape[0])))
            batch_connectivities.append(sp.hstack((adata_batch_list[0].obsp[adj_key], after_batch_extension)))
        elif i == (len(adata_batch_list) - 1):  # Last batch
            before_batch_extension = sp.csr_matrix((adata_batch_list[i].shape[0], (adata.shape[0] - adata_batch_list[i].shape[0])))
            batch_connectivities.append(sp.hstack((before_batch_extension, adata_batch_list[i].obsp[adj_key])))
        else:  # Middle batches
            before_extension = sp.csr_matrix((adata_batch_list[i].shape[0], len_before_batch))
            after_extension = sp.csr_matrix(
                (adata_batch_list[i].shape[0], (adata.shape[0] - adata_batch_list[i].shape[0] - len_before_batch))
            )
            batch_connectivities.append(sp.hstack((before_extension, adata_batch_list[i].obsp[adj_key], after_extension)))
        len_before_batch += adata_batch_list[i].shape[0]

    adata.obsp[adj_key] = sp.vstack(batch_connectivities)

    # Feature extraction and graph construction
    # n = adata.shape[0]
    A = adata.obsp["spatial_connectivities"].copy()
    features = adata.X.toarray().copy()
    num_features = features.shape[1]

    if not slice_inference:
        # Neighborhood feature computation
        neighbor_avg = compute_neighbor_average(adata, A)

        # Create environmental features from neighborhood expression
        df_env = pd.DataFrame(neighbor_avg / n_neighbors, index=adata.obs.index, columns=adata.var.index)
        # env_feat = torch.tensor(np.nan_to_num(df_env.values.astype("float32")), dtype=torch.float)

        # KNN graph construction
        batch_list = adata.obs[batch_name].values
        batch_list = np.asarray(batch_list).ravel()
        if df_env.shape[1] < 31:
            if knn_corrected:
                import bbknn.matrix

                distances, connectivities, parameters = bbknn.matrix.bbknn(df_env.values.astype("float32"), batch_list)
                adj = connectivities.copy()
            else:
                # Direct KNN for low-dimensional features
                train_neighbors = NearestNeighbors(n_neighbors=31, metric="euclidean").fit(np.nan_to_num(df_env.values.astype("float32")))
                adj = train_neighbors.kneighbors_graph(np.nan_to_num(df_env.values.astype("float32")))
        else:
            if knn_corrected:
                pca_model = PCA(n_components=30, random_state=seed)
                pca_matrix = pca_model.fit_transform(df_env.values.astype("float32"))
                import bbknn.matrix

                distances, connectivities, parameters = bbknn.matrix.bbknn(pca_matrix, batch_list)
                adj = connectivities.copy()
            else:
                pca_model = PCA(n_components=30, random_state=seed)
                decomposed_x = pca_model.fit_transform(df_env.values.astype("float32"))
                train_neighbors = NearestNeighbors(n_neighbors=31, metric="euclidean").fit(np.nan_to_num(decomposed_x.astype("float32")))
                adj = train_neighbors.kneighbors_graph(np.nan_to_num(decomposed_x.astype("float32")))

        # Combine spatial and biological graphs
        A = A + adj
        A[A > 1] = 1

        # Convert to PyTorch format
        edge_index = torch.tensor(A.nonzero(), dtype=torch.long)
        node_feat = torch.tensor(features, dtype=torch.float)

        # Graph preprocessing
        edge_index = to_undirected(edge_index)
        edge_index, _ = remove_self_loops(edge_index)
        edge_index, _ = add_self_loops(edge_index, num_nodes=node_feat.shape[0])
        edge_index = edge_index.to(torch.long)
        num_features = node_feat.shape[1]

    # Device setup
    device = torch.device(f"cuda:{GPU}") if torch.cuda.is_available() else torch.device("cpu")

    # Inference
    if slice_inference:
        if infer_device == "cpu":
            device = "cpu"

        # Load pre-trained model
        model = TISCOPE(num_features, num_heads, [["fc", num_features, len(adata_ref.obs[batch_name].cat.categories), "relu"]]).to(device)
        pretrained_dict = torch.load(os.path.join(model_path, "model.pt"), map_location=lambda storage, loc: storage)
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        model.eval()

        # Per-slice inference
        embedding = pd.DataFrame(index=adata.obs.index, columns=[f"latent_{i}" for i in range(10)])
        tq = tqdm(slices, desc="Slice-wise inference")
        for s in tq:
            tq.set_postfix(slice=s)
            slice_data = adata[adata.obs[slice_name] == s]
            edge_index = torch.tensor(slice_data.obsp["spatial_connectivities"].nonzero(), dtype=torch.long)
            x = torch.tensor(slice_data.X.toarray(), dtype=torch.float)

            with torch.no_grad():
                z, _ = model.encoder(x.to(device), edge_index.to(device))

            embedding.loc[slice_data.obs.index] = z.cpu().numpy()

            del x, z, edge_index
            torch.cuda.empty_cache()
        tq.close()

        adata.obsm["latent"] = embedding.loc[adata.obs.index].values.astype(float)
    else:
        # Whole dataset inference
        if infer_device == "cpu":
            device = "cpu"

        model = TISCOPE(num_features, num_heads, [["fc", num_features, len(adata_ref.obs[batch_name].cat.categories), "relu"]]).to(device)
        pretrained_dict = torch.load(os.path.join(model_path, "model.pt"), map_location=lambda storage, loc: storage)
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        model.eval()

        with torch.no_grad():
            z, _ = model.encoder(node_feat.to(device), edge_index.to(device))
        adata.obsm["latent"] = z.cpu().numpy().copy()

    # Combine reference and query data
    adata = ad.concat([adata_ref, adata], label="projection", keys=["reference", "query"], index_unique=None)
    adata.obs = adata.obs.astype(str)  # Ensure string type for compatibility
    output_path = os.path.join(outdir, outfile)
    adata.write(output_path)
    print(f"Combined data saved to {output_path}")

    # Compute neighbors and UMAP on combined data
    print("Computing neighbors and UMAP for combined data...")
    sc.pp.neighbors(adata, n_neighbors=20, n_pcs=10, use_rep="latent", random_state=42, key_added="SPACE")
    sc.tl.umap(adata, random_state=42, neighbors_key="SPACE")

    # Save results
    adata.write(output_path)
    print(f"Projection results saved to {output_path}")

    return adata
