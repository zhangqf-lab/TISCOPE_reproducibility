import os
import pickle
import sys
import time
import warnings

import anndata as ad
import cellcharter as cc
import numpy as np
import scanpy as sc
import scipy.sparse as sp
import squidpy as sq
import torch
from scvi.model import SCVI
from torch_geometric.seed import seed_everything

warnings.filterwarnings("ignore")


def run_cellcharter(
    adata,
    outdir=None,
    n_neighbors=15,
    batch_key="batch",
    spatial_key="spatial",
    calculate_umap=False,
    return_scalability_results=False,
    hvgs=None,
):
    """adata input should contain raw counts."""
    model_name = "CellCharter"
    latent_key = f"{model_name}_latent"
    adata.layers["counts"] = adata.X.copy()

    elapsed_time = 0
    peak_gpu_memory = 0
    tstart = time.time()
    torch.cuda.reset_peak_memory_stats()

    sc.pp.filter_cells(adata, min_counts=0)
    sc.pp.filter_genes(adata, min_cells=0)
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)

    if hvgs == "predefined":
        adata = adata[:, adata.var.highly_variable].copy()
        print(f"Selecting {adata.shape[1]} highly variable genes.")
    elif isinstance(hvgs, int):
        sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=hvgs)
        adata = adata[:, adata.var.highly_variable].copy()
        print(f"Selecting {adata.shape[1]} highly variable genes.")
    elif hvgs is None:
        pass
    else:
        raise ValueError("hvgs should be 'predefined', int, or None")
        

    # do scvi
    SCVI.setup_anndata(adata, layer="counts", batch_key=batch_key)
    model = SCVI(adata)
    model.train(early_stopping=True, enable_progress_bar=True)
    adata.obsm["X_scVI"] = model.get_latent_representation().astype(np.float32)

    # Compute spatial neighborhood graph
    sq.gr.spatial_neighbors(
        adata,
        library_key=batch_key,
        coord_type="generic",
        spatial_key=spatial_key,
        n_neighs=n_neighbors,
        delaunay=True,
    )

    # Use CellCharter as per tutorial
    cc.gr.remove_long_links(adata)
    cc.gr.aggregate_neighbors(
        adata,
        n_layers=3,
        use_rep="X_scVI",
        out_key=latent_key,
        sample_key=batch_key,
    )

    elapsed_time = time.time() - tstart
    peak_gpu_memory = torch.cuda.max_memory_allocated()
    scalability_results = {
        "elapsed_time": elapsed_time,
        "peak_gpu_memory": peak_gpu_memory,
    }

    # save latent
    if outdir is not None:
        latent = adata.obsm[latent_key].copy()
        pickle.dump(latent, open(os.path.join(outdir, "latent.pkl"), "wb"))

    if calculate_umap:
        print("Calculating UMAP...")
        sc.pp.neighbors(adata, use_rep=latent_key, n_neighbors=20)
        sc.tl.umap(adata)

    # Save the results
    if outdir is not None:
        os.makedirs(outdir, exist_ok=True)
        adata.var.index.name = None
        adata.write_h5ad(os.path.join(outdir, "adata.h5ad"))
        print(f"Results saved to {outdir}/adata.h5ad")

    return adata if not return_scalability_results else (adata, scalability_results)


def main():
    method = "CellCharter"
    outdir = f"/data1/ningweixi/spatial/SPACEX_Benchmark/integration_benchmark/{method}"
    for dset in [
        # "AB",
        # "AD",
        # "mouse_brain_RS",
        # "mouse_brain_tech2",
        # "heart",
        # "kidney",
        "Liulab_heart",
        # "simu2",
    ]:
        print(f"Running {method} for dataset: {dset}")
        batch_key = "batch"
        spatial_key = "spatial"
        hvgs = None

        ### dataset specific code ###
        if dset == "AD":
            adata = sc.read_h5ad("/data2/liyuzhe/data/SPACEX/adata_ADmouse_counts.h5ad")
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
                "/data2/liyuzhe/data/SPACEX/BrainAgingSpatialAtlas_counts_MERFISH.h5ad"
            )
            adata = adata[adata.obs.age.isin(["4wk", "24wk"])]
            adata.X = sp.csr_matrix(adata.layers["counts"])
        elif dset == "mouse_brain_tech2":
            adata = sc.read("/data2/liyuzhe/data/SPACEX/adata_mouse_brain_tech2.h5ad")
            adata.layers["counts"] = adata.X.copy()
            adata.X = sp.csr_matrix(adata.X)
        elif dset == "mouse_brain_RS":
            adata = sc.read_h5ad(
                "/data2/liyuzhe/data/SPACEX/SCP1835/other/2023-05-05-Brain-combined.h5ad"
            )
            idx = adata.obs.dropna().index
            adata = adata[idx]
            # adata = adata[:, adata.var.highly_variable]
            hvgs = "predefined"
            adata.layers["counts"] = adata.layers["raw"].copy()
            adata.X = sp.csr_matrix(adata.layers["raw"])
            adata.obs["batch"] = adata.obs["protocol-replicate"].copy()
            adata.obsm["spatial"] = adata.obs[["column", "row"]].values.copy()
            adata.obs = adata.obs.astype(str)
        elif dset == "heart":
            adata = sc.read_h5ad(
                "/data2/liyuzhe/data/SPACEX/overall_heart_counts_merfish.h5ad"
            )
            adata.X = adata.layers["counts"].copy()
        elif dset == "kidney":
            adata = sc.read_h5ad(
                "/data2/liyuzhe/data/SPACEX/zenodo_12709329/adata.h5ad"
            )
            adata.layers["counts"] = adata.X.copy()
            adata.X = sp.csr_matrix(adata.X)
        elif dset == "Liulab_heart":
            adata = sc.read_h5ad(
                "/data2/liyuzhe/data/SPACEX/adata_Liulab_heart_raw.h5ad"
            )
            adata.layers["counts"] = adata.X.copy()
            adata.X = sp.csr_matrix(adata.X)
            # adata = adata[:, adata.var.highly_variable]
            hvgs = "predefined"
        elif dset == "simu2":
            adata = sc.read_h5ad("/data2/liyuzhe/data/SPACEX/Simulation_data2.h5ad")
            adata.X = sp.csr_matrix(adata.layers["counts"])
        else:
            raise ValueError(f"Unknown dataset: {dset}")
        ### end of dataset specific code ###

        adata.obs[batch_key] = adata.obs[batch_key].astype("category")
        adata.obsm[spatial_key] = adata.obsm[spatial_key].astype(float)
        # adata.var = adata.var.astype(str)
        print(f"\n* Starting {method} for dataset: {dset}")
        os.makedirs(os.path.join(outdir, dset), exist_ok=True)
        _ = run_cellcharter(
            adata,
            outdir=os.path.join(outdir, dset),
            batch_key=batch_key,
            spatial_key=spatial_key,
            calculate_umap=True,
            hvgs=hvgs,
        )
        print(f"* {method} completed for dataset: {dset}")


if __name__ == "__main__":
    main()
