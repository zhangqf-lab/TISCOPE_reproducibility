"""BANKSY with per-batch PCA and Harmony integration.

Use 15 neighbors, lambda 0.8 and 20 PCs on normalized counts without log1p."""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import anndata as ad
import scanpy as sc
import scipy.sparse as sp
from banksy.embed_banksy import generate_banksy_matrix
from banksy.initialize_banksy import initialize_banksy
from sklearn.decomposition import PCA
import numpy as np


def run_banksy(
    adata,
    outdir=None,
    n_neighbors=15,
    batch_key="batch",
    spatial_key="spatial",
    return_scalability_results=False,
    hvgs=None,
):
    """adata input should contain raw counts."""
    model_name = "BANKSY"
    latent_key = f"{model_name}_latent"

    elapsed_time = 0
    peak_gpu_memory = 0  # not a gpu app
    tstart = time.time()

    # BANKSY input is filtered and normalized data w/o log transformation
    sc.pp.filter_cells(adata, min_counts=0)
    sc.pp.filter_genes(adata, min_cells=0)
    sc.pp.normalize_total(adata)

    if hvgs == "predefined":
        adata = adata[:, adata.var.highly_variable]
        print(f"Selecting {adata.shape[1]} highly variable genes.")
    elif isinstance(hvgs, int):
        sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=hvgs)
        adata = adata[:, adata.var.highly_variable]
        print(f"Selecting {adata.shape[1]} highly variable genes.")
    elif hvgs is None:
        pass
    else:
        raise ValueError("hvgs should be 'predefined', int, or None")

    # Set default model hyperparams
    max_m = 1  # use both mean and AFT
    nbr_weight_decay = (
        "scaled_gaussian"  # can also choose "reciprocal", "uniform" or "ranked"
    )
    lambda_list = [0.8]

    def banksy_batch(adata):
        # Define spatial coordinates
        adata.obs["spatial_x"] = adata.obsm[spatial_key][:, 0]
        adata.obs["spatial_y"] = adata.obsm[spatial_key][:, 1]

        stdout = sys.stdout
        sys.stdout = open(os.devnull, "w")  # Suppress print statements
        try:
            banksy_dict = initialize_banksy(
                adata,
                ("spatial_x", "spatial_y", spatial_key),
                n_neighbors,
                nbr_weight_decay=nbr_weight_decay,
                max_m=max_m,
            )

            banksy_dict, banksy_matrix = generate_banksy_matrix(
                adata, banksy_dict, lambda_list, max_m
            )

            # Use the same 20 PC scores as the study for Harmony.
            matrix = banksy_matrix.X
            matrix = matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix).copy()
            matrix[np.isnan(matrix)] = 0
            pcs = PCA(n_components=20).fit_transform(matrix)
        finally:
            sys.stdout.close()
            sys.stdout = stdout  # Restore print statements

        adata.obsm[latent_key] = pcs
        return adata

    batches = adata.obs[batch_key].unique()
    adata_batch_list = []
    for batch in batches:
        print(f"Processing batch: {batch}")
        adata_batch = adata[adata.obs[batch_key] == batch].copy()
        adata_batch = banksy_batch(adata_batch)
        adata_batch_list.append(adata_batch)
    adata_banksy = ad.concat(adata_batch_list, join="outer")

    # Integrate with harmony
    sc.external.pp.harmony_integrate(
        adata_banksy,
        batch_key,
        basis=latent_key,
        adjusted_basis=f"{latent_key}_harmony",
    )

    elapsed_time = time.time() - tstart
    scalability_results = {
        "elapsed_time": elapsed_time,
        "peak_gpu_memory": peak_gpu_memory,
    }

    # Save the results
    if outdir is not None:
        os.makedirs(outdir, exist_ok=True)
        adata_banksy.write_h5ad(os.path.join(outdir, "adata.h5ad"))
        print(f"Results saved to {outdir}/adata.h5ad")

    return (
        adata_banksy
        if not return_scalability_results
        else (adata_banksy, scalability_results)
    )
