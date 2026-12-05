import scanpy as sc
import pandas as pd
import numpy as np
import anndata as ad
from anndata import AnnData
import scipy.sparse as sp

def get_adata(dset):
    """
    dset: ["AB", "AD", "mouse_brain_RS", "mouse_brain_tech2", "heart", "kidney", "Liulab_heart", "simu2"]
    batch_key: "batch"
    spatial_key: "spatial"
    """
    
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
        specie = 'mouse'
        
    elif dset == "AB":
        adata = sc.read(
            "/data2/liyuzhe/data/SPACEX/BrainAgingSpatialAtlas_counts_MERFISH.h5ad"
        )
        adata = adata[adata.obs.age.isin(["4wk", "24wk"])]
        adata.X = sp.csr_matrix(adata.layers["counts"])
        specie = 'mouse'
    
    elif dset == "mouse_brain_tech2":
        adata = sc.read("/data2/liyuzhe/data/SPACEX/adata_mouse_brain_tech2.h5ad")
        adata.layers["counts"] = adata.X.copy()
        adata.X = sp.csr_matrix(adata.X)
        specie = 'mouse'
    
    elif dset == "mouse_brain_RS":
        adata = sc.read_h5ad("/data2/liyuzhe/data/SPACEX/SCP1835/other/2023-05-05-Brain-combined.h5ad")
        idx = adata.obs.dropna().index
        adata = adata[idx]
        adata.layers["counts"] = adata.layers["raw"].copy()
        adata.X = sp.csr_matrix(adata.layers["raw"])
        adata.obs["batch"] = adata.obs["protocol-replicate"].copy()
        adata.obsm["spatial"] = adata.obs[["column", "row"]].values.copy()
        adata.obs = adata.obs.astype(str)
        specie = 'mouse'
        
    elif dset == "heart":
        adata = sc.read_h5ad("/data2/liyuzhe/data/SPACEX/overall_heart_counts_merfish.h5ad")
        adata.X = adata.layers["counts"].copy()
        specie = 'human'
    
    elif dset == "kidney":
        adata = sc.read_h5ad("/data2/liyuzhe/data/SPACEX/zenodo_12709329/adata.h5ad")
        adata.layers["counts"] = adata.X.copy()
        adata.X = sp.csr_matrix(adata.X)
        specie = 'mouse'
    
    elif dset == "Liulab_heart":
        adata = sc.read_h5ad("/data2/liyuzhe/data/SPACEX/adata_Liulab_heart_raw.h5ad")
        adata = adata.raw.to_adata()
        adata.layers["counts"] = adata.X.copy()
        adata.X = sp.csr_matrix(adata.X)
        specie = 'mouse'
        
    elif dset == "simu2":
        adata = sc.read_h5ad("/data2/liyuzhe/data/SPACEX/Simulation_data2.h5ad")
        adata.X = sp.csr_matrix(adata.layers["counts"])
        specie = 'human'
    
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


def getNClusters(
    adata,
    n_cluster,
    range_min=0,
    range_max=3,
    max_steps=20,
    method="louvain",
    random_state=42,
    neighbors_key=None,
    key_added=None,
    verbose=True,
    use_rapids=False,
):
    """
    Function will test different settings of louvain to obtain the target number of clusters.
    adapted from the function from the Pinello lab. See: https://github.com/pinellolab/scATAC-benchmarking
    It can get cluster for both louvain and leiden.
    You can specify the obs variable name as key_added.
    """
    if use_rapids:
        import rapids_singlecell as rsc
    louvain = rsc.tl.louvain if use_rapids else sc.tl.louvain
    leiden = rsc.tl.leiden if use_rapids else sc.tl.leiden

    this_step = 0
    this_min = float(range_min)
    this_max = float(range_max)
    while this_step < max_steps:
        if verbose:
            print("step " + str(this_step))
        this_resolution = this_min + ((this_max - this_min) / 2)

        if method == "louvain":
            key_added = "louvain" if key_added is None else key_added
            louvain(
                adata,
                resolution=this_resolution,
                key_added=key_added,
                random_state=random_state,
                neighbors_key=neighbors_key,
            )
        elif method == "leiden":
            key_added = "leiden" if key_added is None else key_added
            leiden(
                adata,
                resolution=this_resolution,
                key_added=key_added,
                random_state=random_state,
                neighbors_key=neighbors_key,
            )
        else:
            raise ValueError(f"Unknown method: {method}. Use 'louvain' or 'leiden'.")

        this_clusters = adata.obs[key_added].nunique()
        this_clusters_lst = adata.obs[key_added].tolist()
        if verbose:
            print(
                "got " + str(this_clusters) + " at resolution " + str(this_resolution)
            )

        if this_clusters > n_cluster:
            this_max = this_resolution
        elif this_clusters < n_cluster:
            this_min = this_resolution
        elif this_clusters == n_cluster:
            return this_resolution, this_clusters_lst
        else:
            print("Cannot find the number of clusters")
            print(
                "Clustering solution from last iteration is used:"
                + str(this_clusters)
                + " at resolution "
                + str(this_resolution)
            )
            return this_resolution, this_clusters_lst

        this_step += 1