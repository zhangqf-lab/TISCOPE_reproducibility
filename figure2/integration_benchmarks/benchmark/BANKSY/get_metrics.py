import time
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
import scipy
from scib_metrics.benchmark import Benchmarker, BioConservation, BatchCorrection
from sklearn.metrics.cluster import adjusted_rand_score as ARI
from sklearn.metrics.cluster import normalized_mutual_info_score as NMI
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")


def seed_everything(seed: int) -> None:
    r"""Sets the seed for generating random numbers in :pytorch:`PyTorch`,
    :obj:`numpy` and :python:`Python`.

    Args:
        seed (int): The desired seed.
    """
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def overcorrection_score(
    emb, celltype, n_neighbors=100, n_pools=100, n_samples_per_pool=100
):
    n_neighbors = min(n_neighbors, len(emb) - 1)
    nne = NearestNeighbors(n_neighbors=1 + n_neighbors, n_jobs=8)
    nne.fit(emb)
    kmatrix = nne.kneighbors_graph(emb) - scipy.sparse.identity(emb.shape[0])

    score = 0
    celltype_dict = celltype.value_counts().to_dict()

    for t in range(n_pools):
        indices = np.random.choice(
            np.arange(emb.shape[0]), size=n_samples_per_pool, replace=False
        )
        score += np.mean(
            [
                np.mean(
                    celltype[kmatrix[i].nonzero()[1]][
                        : min(celltype_dict[celltype[i]], n_neighbors)
                    ]
                    == celltype[i]
                )
                for i in indices
            ]
        )

    return 1 - score / float(n_pools)


def main():
    seed_everything(42)
    method = "BANKSY"
    latent_key = f"{method}_latent_harmony"
    for dset in [
        # "AB",
        # "AD",
        "mouse_brain_RS",
        # "mouse_brain_tech2",
        # "heart",
        # "kidney",
        # "Liulab_heart",
        # "simu2",
    ]:
        label_key = None
        batch_key = "batch"
        if dset == "AB":
            label_key = "tissue"
        elif dset == "AD":
            label_key = "tissue"
        elif dset == "mouse_brain_RS":
            label_key = "region"
        elif dset == "mouse_brain_tech2":
            label_key = "tissue_refine"
        elif dset == "heart":
            label_key = "communities"
        elif dset == "kidney":
            label_key = "communities"
        else:
            raise ValueError(f"Unknown dataset: {dset}")

        print(f"\n* Starting evaluation for dataset: {dset} using {method}")
        adata = sc.read_h5ad(
            f"/data1/ningweixi/spatial/SPACEX_Benchmark/integration_benchmark/{method}/{dset}/adata.h5ad"
        )

        # cluster into the number of clusters in the label_key
        N_clusters = adata.obs[label_key].nunique()
        print(f"Number of clusters in {dset}: {N_clusters}. Getting best resolution...")
        best_resolution, got_clusters_lst = getNClusters(
            adata, n_cluster=N_clusters, method="leiden", verbose=True, use_rapids=True
        )
        print(f"Best resolution for {dset}: {best_resolution}")
        adata.obs["leiden"] = got_clusters_lst
        adata.obs["leiden"].to_csv(
            f"/data1/ningweixi/spatial/SPACEX_Benchmark/integration_benchmark/{method}/{dset}/leiden.csv"
        )
        print(f"Leiden labels saved for {dset}.")

        # Maybe the BANKSY latent was named differently
        if "banksy_latent_harmony" in adata.obsm:
            adata.obsm[latent_key] = adata.obsm["banksy_latent_harmony"].copy()
            del adata.obsm["banksy_latent_harmony"]
        if "banksy_latent" in adata.obsm:
            adata.obsm[latent_key] = adata.obsm["banksy_latent"].copy()
            del adata.obsm["banksy_latent"]
        if "BANKST_latent" in adata.obsm:
            adata.obsm[latent_key] = adata.obsm["BANKST_latent"].copy()
            del adata.obsm["BANKST_latent"]
        if "BANKST_latent_harmony" in adata.obsm:
            adata.obsm[latent_key] = adata.obsm["BANKST_latent_harmony"].copy()
            del adata.obsm["BANKST_latent_harmony"]

        # Calculate metrics
        x_latent = adata.obsm[latent_key].copy()
        y_label = adata.obs[label_key].astype(str).tolist()
        y_clust = adata.obs["leiden"].astype(str).tolist()

        # non-scib metrics
        print("Calculating non-scib metrics...")
        t_start = time.time()
        metrics = {
            "ARI": ARI(y_label, y_clust),
            "NMI": NMI(y_label, y_clust),
            "Over correction": overcorrection_score(
                x_latent, adata.obs[label_key], n_neighbors=100
            ),
        }
        print(f"Non-scib metrics calculated in {time.time() - t_start:.2f} seconds.")

        # scib metrics
        print("Calculating scib metrics...")
        t_start = time.time()
        adata.obsm[method] = x_latent
        bm = Benchmarker(
            adata,
            batch_key=batch_key,
            label_key=label_key,
            embedding_obsm_keys=[method],
            n_jobs=12,
            bio_conservation_metrics=BioConservation(
                nmi_ari_cluster_labels_kmeans=False,
            ),
            batch_correction_metrics=BatchCorrection(
                pcr_comparison=False,
            ),
        )
        bm.benchmark()
        print(f"Scib metrics calculated in {time.time() - t_start:.2f} seconds.")

        df = bm.get_results(min_max_scale=False)
        df.to_csv(
            f"/data1/ningweixi/spatial/SPACEX_Benchmark/integration_benchmark/{method}/{dset}/metrics_raw.csv"
        )
        df.drop(
            [
                # "KMeans NMI",
                # "KMeans ARI",
                "Total",
                "Batch correction",
                "Bio conservation",
                # "PCR comparison",
            ],
            axis=1,
            inplace=True,
        )
        df.loc[method, "ARI"] = metrics["ARI"]
        df.loc[method, "NMI"] = metrics["NMI"]
        df.loc[method, "Over correction"] = metrics["Over correction"]
        df.loc["Metric Type", "ARI"] = "Bio conservation"
        df.loc["Metric Type", "NMI"] = "Bio conservation"
        df.loc["Metric Type", "Over correction"] = "Batch correction"
        df = df[
            [
                "Isolated labels",
                "NMI",
                "ARI",
                "Silhouette label",
                "cLISI",
                "Silhouette batch",
                # "BRAS",
                "iLISI",
                "KBET",
                "Graph connectivity",
                "Over correction",
            ]
        ]
        per_class_score = (
            df.transpose()
            .groupby("Metric Type")
            .apply(lambda df: df[method].astype(float).mean())
        )
        per_class_score["Total"] = (
            0.4 * per_class_score["Batch correction"]
            + 0.6 * per_class_score["Bio conservation"]
        )
        per_class_score.name = method
        per_class_score = per_class_score.to_frame().T
        df = pd.concat([df, per_class_score], axis=1)
        df.loc["Metric Type", per_class_score.columns] = "Aggregate score"

        df.to_csv(
            f"/data1/ningweixi/spatial/SPACEX_Benchmark/integration_benchmark/{method}/{dset}/metrics.csv"
        )
        print(f"Metrics saved for {dset} in CSV format.")

        # adata.uns["metrics"] = df.to_dict(orient="list")
        adata.write_h5ad(
            f"/data1/ningweixi/spatial/SPACEX_Benchmark/integration_benchmark/{method}/{dset}/adata_scib.h5ad"
        )
        print(f"Results saved for {dset} in H5AD format.")


if __name__ == "__main__":
    main()
