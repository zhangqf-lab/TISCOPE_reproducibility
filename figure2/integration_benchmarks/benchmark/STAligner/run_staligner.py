import os
import pickle
import time
import warnings

import numpy as np
import scanpy as sc
import scipy
import scipy.sparse as sp
import torch
from staligner.ST_utils import Cal_Spatial_Net
from staligner.train_STAligner import train_STAligner
from torch_geometric.seed import seed_everything

warnings.filterwarnings("ignore")

WAIT_BEFORE_GPU = os.environ.get("WAIT_BEFORE_GPU", 0)


def run_staligner(
    adata,
    outdir=None,
    rad_cutoff=None,  # if None, will be infered so that a mean number of k_for_rad neighbors are found
    k_for_rad=10,  # Ignored if rad_cutoff is not None
    batch_key="batch",
    spatial_key="spatial",
    calculate_umap=False,
    return_scalability_results=False,
    hvgs=None,
):
    """adata input should contain raw counts."""
    model_name = "STAligner"
    latent_key = f"{model_name}_latent"

    seed_everything(42)

    if rad_cutoff is not None and k_for_rad is not None:
        print(f"k_for_rad={k_for_rad} is ignored as rad_cutoff is set.")

    # calculate adjacency matrix

    def infer_target_radius(ad, target_neighbors=10, spatial_key="spatial"):
        xy = ad.obsm[spatial_key]
        if xy.shape[0] <= 50000:
            # use brute force
            dists = scipy.spatial.distance.cdist(xy, xy)
            mean_dist_to_target_neighbor = (
                np.partition(dists, target_neighbors, axis=1)[:, :target_neighbors]
                .max(axis=1)
                .mean()
            )
        else:
            print(
                f"Using approximate method for target radius inference on a large({xy.shape[0]}) dataset."
            )
            xmin, xmax = xy[:, 0].min(), xy[:, 0].max()
            ymin, ymax = xy[:, 1].min(), xy[:, 1].max()
            cells_per_unit = xy.shape[0] / ((xmax - xmin) * (ymax - ymin))
            # pi * r^2 * cells_per_unit = target_neighbors
            mean_dist_to_target_neighbor = np.sqrt(
                target_neighbors / (np.pi * cells_per_unit)
            )

        return mean_dist_to_target_neighbor

    def find_best_radius(
        ad,
        target_mean_neighbors=10,
        max_iter=100,
        spatial_key="spatial",
        tol=1,
        verbose=True,
    ):
        infered_r = infer_target_radius(
            ad, target_neighbors=target_mean_neighbors, spatial_key=spatial_key
        )
        if verbose:
            print(f"Inferred radius: {infered_r:.2f}")
        r_min, r_max = infered_r / 2.0, infered_r * 2.0
        r_this = infered_r
        mean_neighbors = None
        n_iter = 0
        if verbose:
            print("Finding best radius")
        while n_iter < max_iter:
            Cal_Spatial_Net(ad, rad_cutoff=r_this, verbose=False)
            mean_neighbors = ad.uns["Spatial_Net"].shape[0] / ad.shape[0]
            if verbose:
                print(
                    f"Iter [{n_iter + 1}] r_this: {r_this:.2f}, Mean neighbors: {mean_neighbors:.2f}"
                )
            if mean_neighbors < target_mean_neighbors - tol:
                r_min = r_this
                r_this = (r_this + r_max) / 2.0
            elif mean_neighbors > target_mean_neighbors + tol:
                r_max = r_this
                r_this = (r_min + r_this) / 2.0
            else:
                break
            n_iter += 1
        if verbose:
            print(f"Best radius found: {r_this:.2f}")
        return r_this

    elapsed_time = 0
    peak_gpu_memory = 0
    tstart = time.time()
    torch.cuda.reset_peak_memory_stats()

    adj_list = []
    ad_list = []
    for section_id in adata.obs[batch_key].cat.categories:
        print(f"Calc adj: {section_id}")
        ad = adata[adata.obs[batch_key] == section_id].copy()
        # Normalization
        sc.pp.normalize_total(ad, target_sum=1e4)
        sc.pp.log1p(ad)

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

        if rad_cutoff is None:
            tmp_tstart = (
                time.time()
            )  # this part should not be counted into time consumption.
            print(
                f"rad_cutoff is None, trying to infer so that mean neighbors is {k_for_rad}"
            )
            rad_cutoff = find_best_radius(
                ad,
                spatial_key=spatial_key,
                verbose=True,
                target_mean_neighbors=k_for_rad,
            )
            tstart += time.time() - tmp_tstart
        Cal_Spatial_Net(ad, rad_cutoff=rad_cutoff, verbose=True)
        adj_list.append(ad.uns["adj"])
        ad_list.append(ad)

    print("Concatenating batches...")
    adj_concat = scipy.sparse.block_diag(adj_list)
    adata = sc.concat(ad_list)
    adata.uns["edgeList"] = np.nonzero(adj_concat)

    if WAIT_BEFORE_GPU != 0:
        # before load on gpu, wait for user consent
        input("Press Enter to continue loading model on GPU...")

    # train model
    print("Training model...")
    adata.obs["batch_name"] = adata.obs[batch_key].copy()
    adata = train_STAligner(adata, verbose=True, device="cuda:0", key_added=latent_key)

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

    # post-processing
    if calculate_umap:
        print("Calculating UMAP...")
        sc.pp.neighbors(adata, use_rep=latent_key, n_neighbors=20)
        sc.tl.umap(adata)

    # Save the results
    if outdir is not None:
        os.makedirs(outdir, exist_ok=True)
        adata.var.index.name = None
        del adata.uns["edgeList"]  # 'cause this fking tuple is not h5ad savable
        adata.write_h5ad(os.path.join(outdir, "adata.h5ad"))
        print(f"Results saved to {outdir}/adata.h5ad")

    return adata if not return_scalability_results else (adata, scalability_results)


def main():
    method = "STAligner"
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
        rad_cutoff = None  # to be infered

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
        _ = run_staligner(
            adata,
            outdir=os.path.join(outdir, dset),
            batch_key=batch_key,
            spatial_key=spatial_key,
            calculate_umap=True,
            rad_cutoff=rad_cutoff,
            hvgs=hvgs,
        )
        print(f"* {method} completed for dataset: {dset}")


if __name__ == "__main__":
    main()
