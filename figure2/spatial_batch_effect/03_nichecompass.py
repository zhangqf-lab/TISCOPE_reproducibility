#!/usr/bin/env python
"""
03_nichecompass.py - NicheCompass baseline under deformation / partial overlap.

3-stage pipeline per condition (reference train -> query fine-tune -> combine),
saving models + the combined reference_query adata under nichecompass/model/<run>/.
Training only; evaluation and figures are decoupled (04/05), 2026-11-24.
Merged from ../deformation/05_nichecompass_pipeline.py and
../partial_alignment/03_nichecompass_pipeline.py (rotation dropped 2026-11-23).

Runs a subset of conditions (each 3-stage run is ~10-30 min).

Usage (nichecompass env):
    python 03_nichecompass.py --dataset heart_merfish --experiment partial [--gpu 6]
"""

import argparse
import gc
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import squidpy as sq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    get_dataset, get_experiment, sweep_values_for, run_name,
    NICHECOMPASS_KWARGS, ORTHOLOGS_PATH, ORTHOLOGS_HUMAN_COL, ORTHOLOGS_MOUSE_COL,
    SLICE_COL, SPATIAL_KEY, REF_SLICE, QUERY_SLICE,
)
from perturbations import perturb_pair

NC_KEYS = {
    "gpNames": "nichecompass_gp_names",
    "activeGpNames": "nichecompass_active_gp_names",
    "gpTargets": "nichecompass_gp_targets",
    "gpTargetsCategories": "nichecompass_gp_targets_categories",
    "gpSources": "nichecompass_gp_sources",
    "gpSourcesCategories": "nichecompass_gp_sources_categories",
    "latent": "nichecompass_latent",
    "mappingEntity": "mapping_entity",
}
ADJ_KEY = "spatial_connectivities"
BATCH_COL = "batch"


def find_free_gpu(log):
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        )
        gpus = []
        for line in result.stdout.strip().split("\n"):
            idx, mem = line.split(",")
            gpus.append((int(idx.strip()), float(mem.strip())))
        return min(gpus, key=lambda x: x[1])[0]
    except Exception as e:
        log.warning(f"Could not detect GPU: {e}, using GPU 0")
        return 0


def map_genes_to_mouse(adata, log):
    """Map human gene symbols -> mouse orthologs in var_names (panel is human;
    the shipped NicheCompass gene programs are mouse). Unmapped genes keep their
    symbol (they simply match no GP)."""
    orthologs = pd.read_csv(ORTHOLOGS_PATH)
    mapping = dict(zip(orthologs[ORTHOLOGS_HUMAN_COL], orthologs[ORTHOLOGS_MOUSE_COL]))
    old = list(adata.var_names)
    new = [mapping.get(g, g) for g in old]
    n_mapped = sum(1 for o, n in zip(old, new) if o != n)
    adata.var_names = pd.Index(new)
    adata.var_names_make_unique()
    log.info(f"Mapped {n_mapped}/{len(old)} genes human -> mouse")
    return adata


def compute_spatial_graph(adata, n_neighs):
    sq.gr.spatial_neighbors(
        adata, coord_type="generic", spatial_key="spatial", n_neighs=n_neighs,
    )
    adata.obsp[ADJ_KEY] = adata.obsp[ADJ_KEY].maximum(adata.obsp[ADJ_KEY].T)
    return adata


def combine_spatial_graphs(adata_list):
    combined = ad.concat(adata_list, join="inner")
    total_n = combined.shape[0]
    blocks = []
    offset = 0
    for ad_i in adata_list:
        n_i = ad_i.shape[0]
        left = sp.csr_matrix((n_i, offset))
        right = sp.csr_matrix((n_i, total_n - offset - n_i))
        row = sp.hstack([left, ad_i.obsp[ADJ_KEY], right])
        blocks.append(row)
        offset += n_i
    combined.obsp[ADJ_KEY] = sp.vstack(blocks)
    return combined


def extract_gene_programs(log):
    from nichecompass.utils import (
        extract_gp_dict_from_mebocost_ms_interactions,
        extract_gp_dict_from_nichenet_lrt_interactions,
        extract_gp_dict_from_omnipath_lr_interactions,
        filter_and_combine_gp_dict_gps_v2,
    )
    gp_data_dir = Path(NICHECOMPASS_KWARGS["gp_data_dir"])
    ga_data_dir = Path(NICHECOMPASS_KWARGS["ga_data_dir"])
    orthologs = str(ga_data_dir / "human_mouse_gene_orthologs.csv")

    omnipath_gp_dict = extract_gp_dict_from_omnipath_lr_interactions(
        species="mouse", load_from_disk=True, save_to_disk=False,
        lr_network_file_path=str(gp_data_dir / "omnipath_lr_network.csv"),
        gene_orthologs_mapping_file_path=orthologs,
        plot_gp_gene_count_distributions=False,
    )
    nichenet_gp_dict = extract_gp_dict_from_nichenet_lrt_interactions(
        species="mouse", version="v2", keep_target_genes_ratio=1.0,
        max_n_target_genes_per_gp=250, load_from_disk=True, save_to_disk=False,
        lr_network_file_path=str(gp_data_dir / "nichenet_lr_network_v2_mouse.csv"),
        ligand_target_matrix_file_path=str(gp_data_dir / "nichenet_ligand_target_matrix_v2_mouse.csv"),
        gene_orthologs_mapping_file_path=orthologs,
        plot_gp_gene_count_distributions=False,
    )
    mebocost_gp_dict = extract_gp_dict_from_mebocost_ms_interactions(
        species="mouse", dir_path=str(gp_data_dir / "metabolite_enzyme_sensor_gps"),
        plot_gp_gene_count_distributions=False,
    )
    combined = filter_and_combine_gp_dict_gps_v2(
        [omnipath_gp_dict, nichenet_gp_dict, mebocost_gp_dict], verbose=True,
    )
    log.info(f"Combined GPs: {len(combined)}")
    return combined


def add_gp_masks(adata, gp_dict, log):
    from nichecompass.utils import add_gps_from_gp_dict_to_adata
    add_gps_from_gp_dict_to_adata(
        gp_dict=gp_dict, adata=adata,
        gp_targets_mask_key=NC_KEYS["gpTargets"],
        gp_targets_categories_mask_key=NC_KEYS["gpTargetsCategories"],
        gp_sources_mask_key=NC_KEYS["gpSources"],
        gp_sources_categories_mask_key=NC_KEYS["gpSourcesCategories"],
        gp_names_key=NC_KEYS["gpNames"],
        min_genes_per_gp=2, min_source_genes_per_gp=1, min_target_genes_per_gp=1,
    )
    log.info(f"  Added {len(adata.uns.get(NC_KEYS['gpNames'], []))} GPs to adata")
    return adata


def run_experiment(base, exp, value, exp_cfg, gp_dict, exp_dir, log):
    from nichecompass.models import NicheCompass

    name = run_name(exp, value)
    model_dir = exp_dir / "nichecompass" / "model" / name
    model_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"=== {name} ===")

    adata = perturb_pair(base, exp, value, exp_cfg)
    log.info(f"  Perturbed pair: {adata.shape}")
    adata_ref = adata[adata.obs[SLICE_COL] == REF_SLICE].copy()
    adata_query = adata[adata.obs[SLICE_COL] == QUERY_SLICE].copy()

    for a, role in [(adata_ref, "reference"), (adata_query, "query")]:
        a.obs[BATCH_COL] = pd.Categorical([role] * a.n_obs)
        a.obs[NC_KEYS["mappingEntity"]] = role
        if not sp.issparse(a.X):
            a.X = sp.csr_matrix(a.X)

    nc = NICHECOMPASS_KWARGS
    common_model_kwargs = dict(
        counts_key="counts", adj_key=ADJ_KEY,
        cat_covariates_embeds_injection=["gene_expr_decoder"],
        cat_covariates_keys=[BATCH_COL],
        cat_covariates_no_edges=[True],
        cat_covariates_embeds_nums=nc["cat_covariates_embeds_nums"],
        gp_names_key=NC_KEYS["gpNames"],
        active_gp_names_key=NC_KEYS["activeGpNames"],
        gp_targets_mask_key=NC_KEYS["gpTargets"],
        gp_targets_categories_mask_key=NC_KEYS["gpTargetsCategories"],
        gp_sources_mask_key=NC_KEYS["gpSources"],
        gp_sources_categories_mask_key=NC_KEYS["gpSourcesCategories"],
        latent_key=NC_KEYS["latent"],
        conv_layer_encoder="gatv2conv",
        active_gp_thresh_ratio=nc["active_gp_thresh_ratio"],
    )
    train_kwargs = dict(
        n_epochs=nc["n_epochs"], n_epochs_all_gps=nc["n_epochs_all_gps"],
        lr=nc["lr"], lambda_edge_recon=nc["lambda_edge_recon"],
        lambda_gene_expr_recon=nc["lambda_gene_expr_recon"],
        lambda_l1_masked=nc["lambda_l1_masked"], lambda_l1_addon=nc["lambda_l1_addon"],
        edge_batch_size=nc["edge_batch_size"],
        n_sampled_neighbors=nc["n_sampled_neighbors"],
        use_cuda_if_available=True,
    )

    log.info("  Stage 1: Training on slice_0 (reference)...")
    adata_ref = compute_spatial_graph(adata_ref, nc["n_neighbors"])
    adata_ref = add_gp_masks(adata_ref, gp_dict, log)
    model_ref = NicheCompass(adata=adata_ref, **common_model_kwargs)
    model_ref.train(**train_kwargs)
    ref_model_dir = model_dir / "reference"
    ref_model_dir.mkdir(parents=True, exist_ok=True)
    model_ref.save(dir_path=str(ref_model_dir), overwrite=True, save_adata=True,
                   adata_file_name="adata.h5ad")
    log.info("  Reference model saved")
    del model_ref
    gc.collect()

    log.info("  Stage 2: Fine-tuning on slice_1 (query)...")
    adata_query = compute_spatial_graph(adata_query, nc["n_neighbors"])
    adata_query = add_gp_masks(adata_query, gp_dict, log)
    model_query = NicheCompass.load(
        dir_path=str(ref_model_dir), adata=adata_query, adata_file_name="adata.h5ad",
        gp_names_key=NC_KEYS["gpNames"],
        unfreeze_all_weights=False, unfreeze_cat_covariates_embedder_weights=True,
    )
    model_query.train(**train_kwargs)
    query_model_dir = model_dir / "query"
    query_model_dir.mkdir(parents=True, exist_ok=True)
    model_query.save(dir_path=str(query_model_dir), overwrite=True, save_adata=True,
                     adata_file_name="adata.h5ad")
    log.info("  Query model saved")
    del model_query
    gc.collect()

    log.info("  Stage 3: Combining slice_0 + slice_1...")
    adata_ref_saved = ad.read_h5ad(ref_model_dir / "adata.h5ad")
    adata_query_saved = ad.read_h5ad(query_model_dir / "adata.h5ad")
    # Restore slice labels for evaluation (obs carry the reference/query roles)
    adata_ref_saved.obs[SLICE_COL] = REF_SLICE
    adata_query_saved.obs[SLICE_COL] = QUERY_SLICE

    adata_combined = combine_spatial_graphs([adata_ref_saved, adata_query_saved])
    adata_combined = add_gp_masks(adata_combined, gp_dict, log)

    model_combined = NicheCompass.load(
        dir_path=str(query_model_dir), adata=adata_combined, adata_file_name="adata.h5ad",
        gp_names_key=NC_KEYS["gpNames"],
    )
    adata_combined.obsm[NC_KEYS["latent"]], _ = model_combined.get_latent_representation(
        adata=adata_combined, counts_key="counts", adj_key=ADJ_KEY,
        cat_covariates_keys=[BATCH_COL], only_active_gps=True, return_mu_std=True,
        node_batch_size=model_combined.node_batch_size_,
    )
    adata_combined.uns[model_combined.active_gp_names_key_] = model_combined.get_active_gps()
    log.info(f"  Active GPs: {len(adata_combined.uns[model_combined.active_gp_names_key_])}")

    combined_model_dir = model_dir / "reference_query"
    combined_model_dir.mkdir(parents=True, exist_ok=True)
    model_combined.save(dir_path=str(combined_model_dir), overwrite=True,
                        save_adata=True, adata_file_name="adata.h5ad")
    log.info(f"  Saved {combined_model_dir}/adata.h5ad")
    del model_combined
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description="NicheCompass baseline training")
    parser.add_argument("--dataset", required=True, choices=["sagittal3", "heart_merfish"])
    parser.add_argument("--experiment", required=True, choices=["deformation", "partial"])
    parser.add_argument("--gpu", type=int, default=None, help="GPU ID (auto-detect if not set)")
    parser.add_argument("--values", type=float, nargs="+", default=None,
                        help="sweep values to run (default: the nc subset from config)")
    args = parser.parse_args()

    ds_cfg = get_dataset(args.dataset)
    exp_cfg = get_experiment(args.experiment)
    exp_dir = ds_cfg["results_dir"] / args.experiment
    exp_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(exp_dir / "03_nichecompass.log", mode="w")],
    )
    log = logging.getLogger(__name__)

    gpu = args.gpu if args.gpu is not None else find_free_gpu(log)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    with open(exp_dir / "preprocess_metadata.json") as f:
        meta = json.load(f)
    values = args.values if args.values is not None else sweep_values_for(
        args.experiment, exp_cfg, "nichecompass")
    log.info(f"Dataset: {ds_cfg['name']}, experiment: {args.experiment}, GPU: {gpu}, "
             f"values: {values} (nc subset)")

    base_path = exp_dir / "base_pair.h5ad"
    log.info(f"Loading {base_path}")
    base = ad.read_h5ad(base_path)
    base.obs[meta["label_col"]] = base.obs[meta["label_col"]].astype("category")
    log.info(f"Base: {base.shape}, layers: {list(base.layers.keys())}")

    if meta.get("map_genes_to_mouse"):
        log.info("Mapping panel genes human -> mouse for NicheCompass GP matching...")
        base = map_genes_to_mouse(base, log)

    log.info("Extracting gene programs...")
    gp_dict = extract_gene_programs(log)

    for v in values:
        run_experiment(base, args.experiment, v, exp_cfg, gp_dict, exp_dir, log)

    log.info("Done. Evaluate with 04_evaluate.py --source nichecompass.")


if __name__ == "__main__":
    main()
