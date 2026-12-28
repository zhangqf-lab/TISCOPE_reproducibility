"""inference_w_dng variant: re-embed ref and query with the newly fitted full-model
checkpoint using the full DNG graph (A_spatial + A_microenvironment), on the
study-normalized reference and query inputs. Also stores the spatial-only
per-slice inference ("latent", same refitted checkpoint) for validation and
the embedding-concordance analysis (2026-10-15).

Ported from the legacy AB_inf_w_DNG notebook inference_w_DNG; writes
results/inference_w_dng/{adata.h5ad, adata_projection.h5ad} with obsm keys
latent_w_DNG (metrics use this) and latent.

Run: tiscope env python -I 03_inference_w_dng.py
"""

import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
from torch_geometric.utils import add_self_loops, remove_self_loops, to_undirected

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TASK_DIR)
import config  # noqa: E402

from tiscope.function import _build_spatial_graphs, _set_seeds  # noqa: E402
from tiscope.model import TISCOPE  # noqa: E402
from tiscope.utils import compute_neighbor_average  # noqa: E402


def load_full_model(num_features, n_domains):
    model = TISCOPE(num_features, 6, [["fc", num_features, n_domains, "relu"]])
    pretrained = torch.load(config.CONTROL_MODEL, map_location="cpu")
    model_dict = model.state_dict()
    model_dict.update({k: v for k, v in pretrained.items() if k in model_dict})
    model.load_state_dict(model_dict)
    model.eval()
    return model


def infer_w_dng(adata, model, batch_name="batch", k=10, seed=3407):
    """Whole-graph forward on A_spatial + A_microenv (notebook port)."""
    A = adata.obsp["spatial_connectivities"].copy()
    features = (adata.X.toarray() if hasattr(adata.X, "toarray") else np.array(adata.X)).copy()

    neighbor_avg = compute_neighbor_average(adata, A)
    df_env = pd.DataFrame(neighbor_avg / k, index=adata.obs.index, columns=adata.var.index)

    pca_matrix = PCA(n_components=30, random_state=seed).fit_transform(df_env.values.astype("float32"))
    import bbknn.matrix

    _, connectivities, _ = bbknn.matrix.bbknn(pca_matrix, adata.obs[batch_name].values)
    A = A + connectivities
    A[A > 1] = 1

    edge_index = torch.tensor(A.nonzero(), dtype=torch.long)
    n = features.shape[0]
    edge_index = to_undirected(edge_index)
    edge_index, _ = remove_self_loops(edge_index)
    edge_index, _ = add_self_loops(edge_index, num_nodes=n)
    edge_index = edge_index.to(torch.long)

    le = LabelEncoder().fit(adata.obs[batch_name].cat.categories)
    y = torch.tensor(le.transform(adata.obs[batch_name])).long()
    x = torch.tensor(features, dtype=torch.float)
    with torch.no_grad():
        z, _, _ = model(x, edge_index, y)
    return z.numpy().copy()


def infer_spatial_only(adata, model, slice_name="batch"):
    """Per-slice forward on the raw spatial graph (published projection path)."""
    embedding = pd.DataFrame(index=adata.obs.index, columns=[f"latent_{i}" for i in range(model.latent_dim)])
    for s in adata.obs[slice_name].unique():
        sd = adata[adata.obs[slice_name] == s]
        ei = torch.tensor(sd.obsp["spatial_connectivities"].nonzero(), dtype=torch.long)
        x = torch.tensor(sd.X.toarray(), dtype=torch.float)
        with torch.no_grad():
            z, _ = model.encoder(x, ei)
        embedding.loc[sd.obs.index] = z.numpy()
        del x, z, ei
    return embedding.loc[adata.obs.index].values.astype(float)


def paired_cosine_report(tag, z_new, published):
    """Both arrays must already be in the same cell order (caller aligns)."""
    cos = (z_new * published).sum(1) / (np.linalg.norm(z_new, axis=1) * np.linalg.norm(published, axis=1))
    print(f"[validate] {tag}: mean cosine vs refitted full model = {cos.mean():.6f} (min {cos.min():.6f})")


def main():
    _set_seeds(config.TRAIN_PARAMS["seed"])
    outdir = os.path.join(config.RESULTS_DIR, "inference_w_dng")
    os.makedirs(outdir, exist_ok=True)

    parts = {}
    for split, path in [("reference", config.REF_H5AD), ("query", config.QUERY_H5AD)]:
        adata = sc.read_h5ad(path)
        adata, _, _ = _build_spatial_graphs(adata, "batch", config.TRAIN_PARAMS["k"])
        model = load_full_model(adata.n_vars, len(adata.obs["batch"].cat.categories))
        adata.obsm["latent_w_DNG"] = infer_w_dng(adata, model, k=config.TRAIN_PARAMS["k"], seed=config.TRAIN_PARAMS["seed"])
        adata.obsm["latent"] = infer_spatial_only(adata, model)
        parts[split] = adata
        print(f"{split}: {adata.shape}, latent_w_DNG + latent stored")

        # validation: spatial-only inference must match the new full model
        pub = sc.read_h5ad(config.CONTROL_PROJ)
        pub = pub[pub.obs["projection"] == split]
        pub = pub[adata.obs_names]  # align to this split's order
        paired_cosine_report(f"{split} latent (spatial-only)", adata.obsm["latent"], np.asarray(pub.obsm["latent"]))
        del pub

    combined = ad.concat([parts["reference"], parts["query"]], label="projection", keys=["reference", "query"], index_unique=None)

    parts["reference"].write_h5ad(os.path.join(outdir, "adata.h5ad"))
    combined.write_h5ad(os.path.join(outdir, "adata_projection.h5ad"))
    print(f"saved {outdir}/adata.h5ad and adata_projection.h5ad")


if __name__ == "__main__":
    main()
