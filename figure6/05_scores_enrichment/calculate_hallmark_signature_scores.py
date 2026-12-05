import json
import logging
import os

import numpy as np
import pandas as pd
import scanpy as sc
from joblib import Parallel, delayed
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# pathway_info_path = "/data3/ningweixi/enrichr/KEGG_2021_Human.txt"
pathway_info_path = "/data3/ningweixi/enrichr/MSigDB_Hallmark_2020.txt"


def main():
    logger.info("Loading data...")
    adata = sc.read_h5ad("/data3/ningweixi/spatial/novae_merged_20251218/adata_w_meta_full.h5ad")
    dset_genes = json.load(open("/data3/ningweixi/spatial/novae_merged/dset_genes.json")) # use the legacy file is fine

    logger.info("Reading pathway information...")
    pathway_info = {}
    with open(pathway_info_path, "r") as f:
        for i, line in enumerate(f):
            parts = line.strip().split("\t")
            pathway_name = parts[0]
            genes_in_pathway = parts[1:]
            pathway_info[pathway_name] = genes_in_pathway

    logger.info("Calculating scores for each dset...")
    dsets = adata.obs["dataset"].unique().tolist()
    all_scores = pd.DataFrame(index=adata.obs_names, columns=pathway_info.keys())

    def _score_dataset(dset):
        observed_genes = list(set(dset_genes[dset]))
        # make a copy so score_genes can safely modify .obs
        ad = adata[adata.obs["dataset"] == dset, observed_genes].copy()
        res = {}
        for pathway_name, pathway_genes in pathway_info.items():
            pathway_genes = np.unique(pathway_genes).tolist()
            genes = list(set(pathway_genes).intersection(observed_genes))
            if not genes:
                continue
            # use a temporary score column name to avoid collisions
            sc.tl.score_genes(ad, gene_list=genes, score_name="__tmp_score", gene_pool=observed_genes)
            res[pathway_name] = pd.Series(ad.obs["__tmp_score"].values, index=ad.obs_names)
            ad.obs.drop(columns="__tmp_score", inplace=True)
        return dset, res

    # run per-dataset scoring in parallel
    results = Parallel(n_jobs=10, backend="loky")(delayed(_score_dataset)(dset) for dset in tqdm(dsets, desc="Datasets"))

    # collect results into all_scores
    for dset, res in results:
        for pathway_name, series in res.items():
            all_scores.loc[series.index, pathway_name] = series

    all_scores.to_csv("/data3/ningweixi/spatial/novae_merged_20251218/pan_cancer_msigdb_hallmark_scores.csv")
    logger.info("Scores saved to /data3/ningweixi/spatial/novae_merged_20251218/pan_cancer_msigdb_hallmark_scores.csv")


if __name__ == "__main__":
    main()
