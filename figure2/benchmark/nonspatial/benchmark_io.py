"""Shared input preparation and numerical exports for non-spatial methods."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

DATA = Path(__file__).resolve().parents[4] / "data"
LABELS = {
    "AB": "tissue", "AD": "tissue", "mouse_brain_RS": "region",
    "mouse_brain_tech2": "tissue_refine", "heart": "communities",
}


def get_adata(dset):
    """
    dset: ["AB", "AD", "mouse_brain_RS", "mouse_brain_tech2", "heart", "Liulab_heart"]
    batch_key: "batch"
    spatial_key: "spatial"
    """

    if dset == "AD":
        adata = sc.read_h5ad(DATA / "inputs/adata_ADmouse_counts.h5ad")
        adata = adata[
            adata.obs.label.isin(
                [
                    "8months-control-replicate_1",
                    "8months-control-replicate_2",
                    "13months-control-replicate_1",
                    "13months-control-replicate_2",
                ]
            )
        ]
        adata.X = sp.csr_matrix(adata.layers["counts"])

    elif dset == "AB":
        adata = sc.read(
            DATA / "inputs/BrainAgingSpatialAtlas_counts_MERFISH.h5ad"
        )
        adata = adata[adata.obs.age.isin(["4wk", "24wk"])]
        adata.X = sp.csr_matrix(adata.layers["counts"])

    elif dset == "mouse_brain_tech2":
        adata = sc.read(DATA / "inputs/adata_mouse_brain_tech2.h5ad")
        adata.layers["counts"] = adata.X.copy()
        adata.X = sp.csr_matrix(adata.X)

    elif dset == "mouse_brain_RS":
        adata = sc.read_h5ad(DATA / "inputs/2023-05-05-Brain-combined.h5ad")
        idx = adata.obs.dropna().index
        adata = adata[idx]
        adata.layers["counts"] = adata.layers["raw"].copy()
        adata.X = sp.csr_matrix(adata.layers["raw"])
        adata.obs["batch"] = adata.obs["protocol-replicate"].copy()
        adata.obsm["spatial"] = adata.obs[["column", "row"]].values.copy()
        adata.obs = adata.obs.astype(str)

    elif dset == "heart":
        adata = sc.read_h5ad(DATA / "inputs/overall_heart_counts_merfish.h5ad")
        adata.X = adata.layers["counts"].copy()

    elif dset == "Liulab_heart":
        adata = sc.read_h5ad(DATA / "inputs/adata_Liulab_heart_raw.h5ad")
        adata = adata.raw.to_adata()
        adata.layers["counts"] = adata.X.copy()
        adata.X = sp.csr_matrix(adata.X)

    else:
        raise ValueError(f"Unknown dataset: {dset}")

    adata.layers["norm1e4"] = sc.pp.normalize_total(
        adata, inplace=False,
        target_sum=1e4
    )["X"]
    adata.layers["log1p"] = sc.pp.log1p(
        adata.layers["norm1e4"],
        copy=True
    )

    return adata


def cluster_leiden(adata, graph, target):
    """Search up to 20 resolutions for the annotated class count."""
    low, high = 0.0, 3.0
    for _ in range(20):
        resolution = (low + high) / 2
        sc.tl.leiden(adata, resolution=resolution, key_added="leiden",
                     neighbors_key=graph, random_state=42)
        count = adata.obs["leiden"].nunique()
        if count == target:
            break
        if count > target:
            high = resolution
        else:
            low = resolution
    if count != target:
        raise RuntimeError(f"Leiden did not reach {target} clusters after 20 steps (last count {count}).")
    return resolution, adata.obs["leiden"].tolist()


def export_run(adata, dset, rep, save_dir):
    """Keep the embedding and cell annotations in the same order."""
    graph = f"neighbor|{rep}"
    stem = Path(save_dir) / f"{rep.replace('|', '_')}.{dset}"
    sc.pp.neighbors(adata, use_rep=rep, key_added=graph, n_neighbors=20)
    np.save(f"{stem}.emb.npy", adata.obsm[rep])
    if dset == "Liulab_heart":
        # Injury OPS is defined on two-dimensional UMAP coordinates.
        key = f"umap|{rep}"
        sc.tl.umap(adata, neighbors_key=graph, key_added=key)
        np.save(f"{stem}.umap.npy", adata.obsm[key])
        structure = adata.obs["structure"].astype(str)
        condition = adata.obs["condition"].astype(str)
        gt = structure.mask(condition == "injure", "injure")
    else:
        gt = adata.obs[LABELS[dset]]

    resolution, clusters = cluster_leiden(adata, graph, gt.nunique())
    with open(f"{stem}.cluster.pkl", "wb") as handle:
        pickle.dump({"best_resolution": resolution, "got_clusters_lst": clusters}, handle)
    cells = pd.DataFrame({"cell": adata.obs_names, "cluster": clusters,
                          "gt": gt.to_numpy(), "batch": adata.obs["batch"].to_numpy()})
    if dset == "Liulab_heart":
        cells["structure_condition"] = (structure + "_" + condition).to_numpy()
    cells.to_csv(f"{stem}.cluster.csv", index=False)
