"""TISCOPE_integration_noDNG: package TISCOPE_integration with the
microenvironment (DNG) graph disabled — training graph is the per-slice spatial
graph only. Training loop, inference, post-processing and outputs are kept
verbatim from tiscope.function.TISCOPE_integration (only Steps 2-3 of the graph
construction are dropped); ported from the legacy AB_train_no_DNG notebook
(2026-10-15).
"""

import os
from collections import defaultdict

import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.utils import add_self_loops, remove_self_loops, to_undirected
from tqdm.auto import tqdm

from tiscope.function import _build_spatial_graphs, _set_seeds
from tiscope.model import TISCOPE, EarlyStopping


def TISCOPE_integration_noDNG(
    adata,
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
    beta=20.0,
    outdir="./",
    verbose=False,
):
    _set_seeds(seed)
    os.makedirs(outdir, exist_ok=True)

    # Step 1: per-slice spatial graph, block-diagonal (identical to package)
    print("Constructing spatial graph...")
    adata, _, slices = _build_spatial_graphs(adata, slice_name, k)
    adj_key = "spatial_connectivities"

    # DNG ablation: A stays spatial-only (no Steps 2-3 microenvironment graph)
    A = adata.obsp[adj_key].copy()
    features = (adata.X.toarray() if hasattr(adata.X, "toarray") else np.array(adata.X)).copy()

    edge_index = torch.tensor(A.nonzero(), dtype=torch.long)
    node_feat = torch.tensor(features, dtype=torch.float)
    num_nodes = node_feat.shape[0]

    n = num_nodes
    e = edge_index.shape[1]
    d = node_feat.shape[1]
    print(f"Dataset stats - Nodes: {n} | Edges: {e} | Features: {d}")

    edge_index = to_undirected(edge_index)
    edge_index, _ = remove_self_loops(edge_index)
    edge_index, _ = add_self_loops(edge_index, num_nodes=n)
    edge_index = edge_index.to(torch.long)

    le = LabelEncoder()
    le.fit(adata.obs[batch_name].cat.categories)
    y = le.transform(adata.obs[batch_name])
    y = torch.tensor(y).long()

    data_obj = Data(edge_index=edge_index, x=node_feat)
    data_obj.num_nodes = node_feat.shape[0]
    data_obj.n_id = torch.arange(data_obj.num_nodes)
    data_obj.domain = y
    data_obj.train_mask = data_obj.val_mask = data_obj.test_mask = data_obj.y = None
    num_features = data_obj.num_features

    device = torch.device(f"cuda:{GPU}") if torch.cuda.is_available() else torch.device("cpu")
    model = TISCOPE(num_features, num_heads, [["fc", d, len(adata.obs[batch_name].cat.categories), "relu"]]).to(device)

    model.train()
    print("Model architecture:")
    print(model)
    print("Starting TISCOPE (no DNG) training...")

    criterion = nn.MSELoss()
    early_stopping = EarlyStopping(patience=patience, checkpoint_file=os.path.join(outdir, "model.pt"))
    optimizer = torch.optim.Adam([{"params": model.params1, "weight_decay": 1e-4}, {"params": model.params2, "weight_decay": 1e-4}], lr=lr)
    train_loader = NeighborLoader(data_obj, num_neighbors=[20], batch_size=batch_size, shuffle=True)

    for epoch in tqdm(range(0, epoch + 1)):
        model.to(device)
        model.train()

        epoch_loss = defaultdict(float)

        for batch in train_loader:
            x_i = batch.x.to(device)
            edge_index_i = batch.edge_index.to(device)
            y_i = batch.domain.to(device)

            optimizer.zero_grad()
            z_i, _, out_i = model(x_i, edge_index_i, y_i)

            graph_loss = model.graph_loss(z_i, edge_index_i)
            recon_loss = criterion(out_i, x_i)
            loss = {"recon_loss": beta * (1 - alpha) * recon_loss, "graph_loss": alpha * graph_loss}

            sum(loss.values()).backward()
            optimizer.step()

            for k_, v in loss.items():
                epoch_loss[k_] += v.item()

        epoch_loss = {k_: v / len(train_loader) for k_, v in epoch_loss.items()}
        early_stopping(sum(epoch_loss.values()), model)
        if early_stopping.early_stop:
            print(f"Early stopping triggered at epoch {epoch}")
            break

    # Step 6: per-slice inference with the spatial graph only (package default path)
    print("Performing inference...")
    if slice_inference:
        infer_dev = "cpu" if infer_device == "cpu" else device

        model = TISCOPE(num_features, num_heads, [["fc", d, len(adata.obs[batch_name].cat.categories), "relu"]]).to(infer_dev)
        model.load_model(os.path.join(outdir, "model.pt"))
        model.eval()

        embedding = pd.DataFrame(index=adata.obs.index, columns=[f"latent_{i}" for i in range(model.latent_dim)])
        for s in slices:
            slice_data = adata[adata.obs[slice_name] == s]
            ei = torch.tensor(slice_data.obsp[adj_key].nonzero(), dtype=torch.long)
            x = torch.tensor(
                slice_data.X.toarray() if hasattr(slice_data.X, "toarray") else np.array(slice_data.X),
                dtype=torch.float,
            )
            y_s = torch.tensor(le.transform(slice_data.obs[batch_name])).long()

            with torch.no_grad():
                z, _, _ = model(x.to(infer_dev), ei.to(infer_dev), y_s.to(infer_dev))

            embedding.loc[slice_data.obs.index] = z.cpu().numpy()

            del x, y_s, z, ei
            torch.cuda.empty_cache()

        adata.obsm["latent"] = embedding.loc[adata.obs.index].values.astype(float)
    else:
        raise NotImplementedError("whole-graph inference not needed here; use slice_inference=True")

    # Step 7: post-processing (verbatim)
    print("Computing neighbors...")
    sc.pp.neighbors(adata, n_neighbors=20, n_pcs=10, use_rep="latent", random_state=42, key_added="TISCOPE")

    output_path = os.path.join(outdir, "adata.h5ad")
    adata.write(output_path)
    print(f"Results saved to {output_path}")

    return adata
