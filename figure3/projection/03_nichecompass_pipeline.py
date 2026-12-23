#!/usr/bin/env python
"""
03_nichecompass_pipeline.py - NicheCompass 3-stage pipeline for projection.

Usage:
    conda run -n nichecompass python 03_nichecompass_pipeline.py --config configs/AB.yaml [--gpu GPU_ID]
"""

import argparse
import gc
import json
import logging
import os
import random
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import squidpy as sq
import yaml


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def find_free_gpu():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        )
        gpus = []
        for line in result.stdout.strip().split("\n"):
            idx, mem = line.split(",")
            gpus.append((int(idx.strip()), float(mem.strip())))
        best = min(gpus, key=lambda x: x[1])
        log.info(f"Selected GPU {best[0]} ({best[1]:.0f} MB used)")
        return best[0]
    except Exception as e:
        log.warning(f"Could not detect GPU: {e}, using GPU 0")
        return 0


def set_seed(seed):
    """Set global RNG seeds for reproducible NicheCompass training (no native seed hook)."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    log.info(f"Global RNG seeds set to {seed}")


def compute_spatial_graph(adata, n_neighs, library_key=None):
    """Compute spatial neighborhood graph.

    library_key: if given (e.g. the slice/batch column), squidpy builds a separate
    graph per library and blocks them as disconnected components. REQUIRED for
    multi-slice data whose per-slice coordinates overlap (otherwise ~all edges wrongly
    connect cells across slices). For single-slice data the result is unchanged.
    """
    sq.gr.spatial_neighbors(
        adata,
        coord_type="generic",
        spatial_key="spatial",
        n_neighs=n_neighs,
        library_key=library_key,
    )
    adj_key = "spatial_connectivities"
    adata.obsp[adj_key] = adata.obsp[adj_key].maximum(adata.obsp[adj_key].T)
    return adata


def combine_spatial_graphs(adata_list):
    """Combine spatial graphs from multiple AnnData objects as disconnected components."""
    combined = ad.concat(adata_list, join="inner")
    adj_key = "spatial_connectivities"
    total_n = combined.shape[0]

    blocks = []
    offset = 0
    for ad_i in adata_list:
        n_i = ad_i.shape[0]
        left = sp.csr_matrix((n_i, offset))
        right = sp.csr_matrix((n_i, total_n - offset - n_i))
        row = sp.hstack([left, ad_i.obsp[adj_key], right])
        blocks.append(row)
        offset += n_i

    combined.obsp[adj_key] = sp.vstack(blocks)
    return combined


def extract_gene_programs(species, gp_data_dir, ga_data_dir):
    """Extract gene programs from OmniPath, NicheNet, MEBOCOST."""
    from nichecompass.utils import (
        extract_gp_dict_from_mebocost_ms_interactions,
        extract_gp_dict_from_nichenet_lrt_interactions,
        extract_gp_dict_from_omnipath_lr_interactions,
        filter_and_combine_gp_dict_gps_v2,
    )

    gp_data_dir = Path(gp_data_dir)
    ga_data_dir = Path(ga_data_dir)

    log.info("Extracting OmniPath LR gene programs...")
    omnipath_gp_dict = extract_gp_dict_from_omnipath_lr_interactions(
        species=species,
        load_from_disk=True,
        save_to_disk=False,
        lr_network_file_path=str(gp_data_dir / "omnipath_lr_network.csv"),
        gene_orthologs_mapping_file_path=str(ga_data_dir / "human_mouse_gene_orthologs.csv"),
        plot_gp_gene_count_distributions=False,
    )
    log.info(f"OmniPath GPs: {len(omnipath_gp_dict)}")

    log.info("Extracting NicheNet LRT gene programs...")
    nichenet_gp_dict = extract_gp_dict_from_nichenet_lrt_interactions(
        species=species,
        version="v2",
        keep_target_genes_ratio=1.0,
        max_n_target_genes_per_gp=250,
        load_from_disk=True,
        save_to_disk=False,
        lr_network_file_path=str(gp_data_dir / "nichenet_lr_network_v2_mouse.csv"),
        ligand_target_matrix_file_path=str(gp_data_dir / "nichenet_ligand_target_matrix_v2_mouse.csv"),
        gene_orthologs_mapping_file_path=str(ga_data_dir / "human_mouse_gene_orthologs.csv"),
        plot_gp_gene_count_distributions=False,
    )
    log.info(f"NicheNet GPs: {len(nichenet_gp_dict)}")

    log.info("Extracting MEBOCOST metabolite-enzyme-sensor gene programs...")
    mebocost_gp_dict = extract_gp_dict_from_mebocost_ms_interactions(
        species=species,
        dir_path=str(gp_data_dir / "metabolite_enzyme_sensor_gps"),
        plot_gp_gene_count_distributions=False,
    )
    log.info(f"MEBOCOST GPs: {len(mebocost_gp_dict)}")

    log.info("Filtering and combining gene programs...")
    combined = filter_and_combine_gp_dict_gps_v2(
        [omnipath_gp_dict, nichenet_gp_dict, mebocost_gp_dict],
        verbose=True,
    )
    log.info(f"Combined GPs after filtering: {len(combined)}")
    return combined


def add_gp_masks(adata, gp_dict, keys):
    """Add gene program binary masks to AnnData."""
    from nichecompass.utils import add_gps_from_gp_dict_to_adata

    add_gps_from_gp_dict_to_adata(
        gp_dict=gp_dict,
        adata=adata,
        gp_targets_mask_key=keys["gpTargets"],
        gp_targets_categories_mask_key=keys["gpTargetsCategories"],
        gp_sources_mask_key=keys["gpSources"],
        gp_sources_categories_mask_key=keys["gpSourcesCategories"],
        gp_names_key=keys["gpNames"],
        min_genes_per_gp=2,
        min_source_genes_per_gp=1,
        min_target_genes_per_gp=1,
    )
    n_gps = len(adata.uns.get(keys["gpNames"], []))
    log.info(f"Added {n_gps} GPs to adata")
    return adata


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to dataset YAML config")
    parser.add_argument("--gpu", type=int, default=None, help="GPU ID (default: auto-detect)")
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed (sets global torch/numpy/random RNGs before each training stage). "
             "When set, outputs go to results/<name>/nichecompass/seed<seed>/model. "
             "Default (None): unseeded, results/<name>/nichecompass/model.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds = cfg["dataset"]
    nc = cfg["methods"]["nichecompass"]

    name = ds["name"]
    batch_col = ds.get("batch_col", "batch")
    species = ds.get("species", "mouse")

    work_dir = Path(__file__).resolve().parent
    data_dir = work_dir / "results" / name / "preprocess"
    nc_root = work_dir / "results" / name / "nichecompass"
    out_dir = (nc_root if args.seed is None else nc_root / f"seed{args.seed}") / "model"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(out_dir.parent / "03_nichecompass_pipeline.log", mode="w"),
        ],
    )
    global log
    log = logging.getLogger(__name__)

    # GPU
    gpu_id = args.gpu if args.gpu is not None else find_free_gpu()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    from nichecompass.models import NicheCompass

    # AnnData key names
    KEYS = {
        "gpNames": nc.get("gp_names_key", "nichecompass_gp_names"),
        "activeGpNames": nc.get("active_gp_names_key", "nichecompass_active_gp_names"),
        "gpTargets": nc.get("gp_targets_mask_key", "nichecompass_gp_targets"),
        "gpTargetsCategories": nc.get("gp_targets_categories_mask_key", "nichecompass_gp_targets_categories"),
        "gpSources": nc.get("gp_sources_mask_key", "nichecompass_gp_sources"),
        "gpSourcesCategories": nc.get("gp_sources_categories_mask_key", "nichecompass_gp_sources_categories"),
        "latent": nc.get("latent_key", "nichecompass_latent"),
        "mappingEntity": nc.get("ref_col", "mapping_entity"),
    }
    adj_key = "spatial_connectivities"

    # Load preprocessed data
    log.info("Loading preprocessed data...")
    adata_ref = ad.read_h5ad(data_dir / "adata_ref.h5ad")
    adata_query = ad.read_h5ad(data_dir / "adata_query.h5ad")
    log.info(f"Reference: {adata_ref.shape}, Query: {adata_query.shape}")

    # NicheCompass assumes sparse X
    if not sp.issparse(adata_ref.X):
        adata_ref.X = sp.csr_matrix(adata_ref.X)
    if not sp.issparse(adata_query.X):
        adata_query.X = sp.csr_matrix(adata_query.X)

    adata_ref.obs[batch_col] = adata_ref.obs[batch_col].astype("category")
    adata_query.obs[batch_col] = adata_query.obs[batch_col].astype("category")

    # Extract gene programs
    combined_gp_dict = extract_gene_programs(species, nc["gp_data_dir"], nc["ga_data_dir"])

    # ===================================================================
    # Stage 1: Train on reference
    # ===================================================================
    log.info("=== Stage 1: Training on reference ===")
    if args.seed is not None:
        set_seed(args.seed)

    log.info("Computing reference spatial graph...")
    adata_ref = compute_spatial_graph(adata_ref, nc.get("n_neighbors", 4), library_key=batch_col)
    adata_ref.obs[KEYS["mappingEntity"]] = "reference"

    log.info("Adding GP masks to reference...")
    adata_ref = add_gp_masks(adata_ref, combined_gp_dict, KEYS)

    log.info("Initializing NicheCompass model for reference...")
    # pass seed into the constructor: the package default seed=0 resets the
    # global RNGs at construction, which silently undid our set_seed() and made
    # all seed runs start from the seed-0 state (fixed 2026-11-29)
    model_ref = NicheCompass(
        adata=adata_ref,
        counts_key="counts",
        adj_key=adj_key,
        cat_covariates_embeds_injection=["gene_expr_decoder"],
        cat_covariates_keys=[batch_col],
        cat_covariates_no_edges=[True],
        cat_covariates_embeds_nums=nc.get("cat_covariates_embeds_nums", [3]),
        gp_names_key=KEYS["gpNames"],
        active_gp_names_key=KEYS["activeGpNames"],
        gp_targets_mask_key=KEYS["gpTargets"],
        gp_targets_categories_mask_key=KEYS["gpTargetsCategories"],
        gp_sources_mask_key=KEYS["gpSources"],
        gp_sources_categories_mask_key=KEYS["gpSourcesCategories"],
        latent_key=KEYS["latent"],
        conv_layer_encoder="gatv2conv",
        active_gp_thresh_ratio=nc.get("active_gp_thresh_ratio", 0.01),
        seed=0 if args.seed is None else args.seed,
    )

    log.info("Training reference model...")
    model_ref.train(
        n_epochs=nc.get("n_epochs", 400),
        n_epochs_all_gps=nc.get("n_epochs_all_gps", 25),
        lr=nc.get("lr", 0.001),
        lambda_edge_recon=nc.get("lambda_edge_recon", 500000.0),
        lambda_gene_expr_recon=nc.get("lambda_gene_expr_recon", 300.0),
        lambda_l1_masked=nc.get("lambda_l1_masked", 0.0),
        lambda_l1_addon=nc.get("lambda_l1_addon", 30.0),
        edge_batch_size=nc.get("edge_batch_size", 4096),
        n_sampled_neighbors=nc.get("n_sampled_neighbors", 4),
        use_cuda_if_available=True,
        seed=0 if args.seed is None else args.seed,  # Trainer default seed=0 (2026-11-29)
    )

    sc.pp.neighbors(model_ref.adata, use_rep=KEYS["latent"], key_added=KEYS["latent"])
    sc.tl.umap(model_ref.adata, neighbors_key=KEYS["latent"])

    ref_model_dir = out_dir / "reference"
    ref_model_dir.mkdir(parents=True, exist_ok=True)
    model_ref.save(dir_path=str(ref_model_dir), overwrite=True, save_adata=True, adata_file_name="adata.h5ad")
    log.info(f"Reference model saved to {ref_model_dir}")

    del model_ref
    gc.collect()

    # ===================================================================
    # Stage 2: Fine-tune on query
    # ===================================================================
    log.info("=== Stage 2: Fine-tuning on query ===")
    if args.seed is not None:
        set_seed(args.seed)

    log.info("Computing query spatial graph...")
    adata_query = compute_spatial_graph(adata_query, nc.get("n_neighbors", 4), library_key=batch_col)
    adata_query.obs[KEYS["mappingEntity"]] = "query"

    log.info("Adding GP masks to query...")
    adata_query = add_gp_masks(adata_query, combined_gp_dict, KEYS)

    log.info("Loading reference model with query data...")
    model_query = NicheCompass.load(
        dir_path=str(ref_model_dir),
        adata=adata_query,
        adata_file_name="adata.h5ad",
        gp_names_key=KEYS["gpNames"],
        unfreeze_all_weights=False,
        unfreeze_cat_covariates_embedder_weights=True,
    )

    log.info("Fine-tuning on query...")
    model_query.train(
        n_epochs=nc.get("n_epochs", 400),
        n_epochs_all_gps=nc.get("n_epochs_all_gps", 25),
        lr=nc.get("lr", 0.001),
        lambda_edge_recon=nc.get("lambda_edge_recon", 500000.0),
        lambda_gene_expr_recon=nc.get("lambda_gene_expr_recon", 300.0),
        lambda_l1_masked=nc.get("lambda_l1_masked", 0.0),
        lambda_l1_addon=nc.get("lambda_l1_addon", 30.0),
        edge_batch_size=nc.get("edge_batch_size", 4096),
        n_sampled_neighbors=nc.get("n_sampled_neighbors", 4),
        use_cuda_if_available=True,
        seed=0 if args.seed is None else args.seed,  # Trainer default seed=0 (2026-11-29)
    )

    query_model_dir = out_dir / "query"
    query_model_dir.mkdir(parents=True, exist_ok=True)
    model_query.save(dir_path=str(query_model_dir), overwrite=True, save_adata=True, adata_file_name="adata.h5ad")
    log.info(f"Query model saved to {query_model_dir}")

    del model_query
    gc.collect()

    # ===================================================================
    # Stage 3: Combine reference + query and compute latent
    # ===================================================================
    log.info("=== Stage 3: Combining reference + query ===")
    if args.seed is not None:
        set_seed(args.seed)

    adata_ref_saved = ad.read_h5ad(ref_model_dir / "adata.h5ad")
    adata_query_saved = ad.read_h5ad(query_model_dir / "adata.h5ad")

    log.info("Combining spatial graphs as disconnected components...")
    adata_combined = combine_spatial_graphs([adata_ref_saved, adata_query_saved])

    log.info("Adding GP masks to combined data...")
    adata_combined = add_gp_masks(adata_combined, combined_gp_dict, KEYS)

    log.info("Loading query model with combined data...")
    model_combined = NicheCompass.load(
        dir_path=str(query_model_dir),
        adata=adata_combined,
        adata_file_name="adata.h5ad",
        gp_names_key=KEYS["gpNames"],
    )

    log.info("Computing latent representation for combined data...")
    adata_combined.obsm[KEYS["latent"]], _ = model_combined.get_latent_representation(
        adata=adata_combined,
        counts_key="counts",
        adj_key=adj_key,
        cat_covariates_keys=[batch_col],
        only_active_gps=True,
        return_mu_std=True,
        node_batch_size=model_combined.node_batch_size_,
    )

    log.info("Computing active GPs...")
    adata_combined.uns[model_combined.active_gp_names_key_] = model_combined.get_active_gps()
    active_gp_count = len(adata_combined.uns[model_combined.active_gp_names_key_])
    log.info(f"Active GPs: {active_gp_count}")

    log.info("Computing neighbors and UMAP...")
    sc.pp.neighbors(adata_combined, use_rep=KEYS["latent"], key_added=KEYS["latent"])
    sc.tl.umap(adata_combined, neighbors_key=KEYS["latent"])

    combined_model_dir = out_dir / "reference_query"
    combined_model_dir.mkdir(parents=True, exist_ok=True)
    model_combined.save(
        dir_path=str(combined_model_dir), overwrite=True, save_adata=True, adata_file_name="adata.h5ad",
    )
    log.info(f"Combined model saved to {combined_model_dir}")
    log.info(f"Combined latent shape: {adata_combined.obsm[KEYS['latent']].shape}")

    log.info("Done.")


if __name__ == "__main__":
    main()
