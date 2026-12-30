"""CellCharter integration using scVI and a Delaunay spatial graph."""

import os
import pickle
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cellcharter as cc
import numpy as np
import scanpy as sc
import squidpy as sq
import torch
from scvi.model import SCVI

warnings.filterwarnings("ignore")


def run_cellcharter(
    adata,
    outdir=None,
    n_neighbors=15,
    batch_key="batch",
    spatial_key="spatial",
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

    # Save the results
    if outdir is not None:
        os.makedirs(outdir, exist_ok=True)
        adata.var.index.name = None
        adata.write_h5ad(os.path.join(outdir, "adata.h5ad"))
        print(f"Results saved to {outdir}/adata.h5ad")

    return adata if not return_scalability_results else (adata, scalability_results)
