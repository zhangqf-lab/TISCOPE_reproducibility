import os
import sys

import anndata as ad
import scanpy as sc
import scipy.sparse as sp
from banksy.embed_banksy import generate_banksy_matrix
from banksy.initialize_banksy import initialize_banksy
from banksy_utils.umap_pca import pca_umap
import time


def run_banksy(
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
    pca_dims = [20]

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
                plt_edge_hist=False,
                plt_nbr_weights=False,
                plt_agf_angles=False,  # takes long time to plot
                plt_theta=False,
            )

            banksy_dict, banksy_matrix = generate_banksy_matrix(
                adata, banksy_dict, lambda_list, max_m
            )

            pca_umap(
                banksy_dict,
                pca_dims=pca_dims,
                add_umap=True,
                plt_remaining_var=False,
            )
        finally:
            sys.stdout.close()
            sys.stdout = stdout  # Restore print statements

        adata.obsm[latent_key] = banksy_dict[nbr_weight_decay][lambda_list[0]][
            "adata"
        ].obsm["reduced_pc_20"]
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

    if calculate_umap:
        print("Calculating UMAP...")
        sc.pp.neighbors(adata_banksy, use_rep=f"{latent_key}_harmony", n_neighbors=20)
        sc.tl.umap(adata_banksy)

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


def main():
    method = "BANKSY"
    outdir = f"/data1/ningweixi/spatial/SPACEX_Benchmark/integration_benchmark/{method}"
    for dset in [
        # "AB",
        # "AD",
        "mouse_brain_RS",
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
        _ = run_banksy(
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
