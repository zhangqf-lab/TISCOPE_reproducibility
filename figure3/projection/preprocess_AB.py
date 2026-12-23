#!/usr/bin/env python
"""
preprocess_AB.py - Standalone preprocessing for the AB (Brain Aging Spatial Atlas
MERFISH) projection benchmark.

Source: BrainAgingSpatialAtlas_MERFISH.h5ad — mouse brain MERFISH, 374-gene panel,
        cells annotated across ages (4wk / 24wk / 90wk) and 8 tissue regions.

Split semantics (mirrors liyuzhe's 1_AB.ipynb, where the pre-trained reference is the
young brain and the projected query is the aged brain):
    Reference = young (age in [4wk, 24wk])
    Query     = aged (age == 90wk)
    Label     = tissue (8 brain regions; present in both sides -> no query-only labels)

Both sides are re-derived from the SAME atlas file so TISCOPE and NicheCompass train on
identical data (the notebook reuses a pre-trained TISCOPE reference, which cannot be
shared with NicheCompass — so we re-derive the young reference from raw counts instead).

Preprocessing follows the notebook:
    .X <- .raw.X (raw counts), filter_cells(min_counts=50), filter_genes(min_cells=10),
    normalize_total (library default), log1p.
Spatial coordinates use obsm['X_spatial'] (re-centered per-slice microns, matching the
notebook reference scale), stored under the standard obsm['spatial'] key.
Batch = donor_id + "-slice_" + slice (multi-value, preserved per side like colitis).

Usage:
    conda run -n tiscope python preprocess_AB.py
"""

import json
import logging
import sys
from pathlib import Path

import anndata as ad
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

sc._settings.settings._vector_friendly = True


# ---------------------------------------------------------------------------
# Hardcoded configuration
# ---------------------------------------------------------------------------

DATA_PATH = "../../../data/inputs/BrainAgingSpatialAtlas_MERFISH.h5ad"
LABEL_COL = "tissue"            # brain region label evaluated
BATCH_COL = "batch"             # donor_id-slice_N (created below)
SPATIAL_SRC_KEY = "X_spatial"   # re-centered per-slice coords in the source file
SPATIAL_DST_KEY = "spatial"     # standard key expected by TISCOPE / NicheCompass
GENE_SYMBOL_COL = "feature_name"
REF_AGES = ["4wk", "24wk"]      # young reference
QUERY_AGES = ["90wk"]           # aged query
SPECIES = "mouse"
MIN_COUNTS = 50                 # notebook: sc.pp.filter_cells(min_counts=50)
MIN_CELLS = 10                  # notebook: sc.pp.filter_genes(min_cells=10)
# normalize_total uses the library default (median of total counts) rather than the
# framework's 10000 target, matching the notebook — MERFISH is a 374-gene targeted
# panel, so per-cell totals are small and a 10000 target would over-scale.
SPOT_SIZE = 25.0                # for sc.pl.spatial on micron coords (tunable)

WORK_DIR = Path(__file__).resolve().parent
OUT_DIR = WORK_DIR / "results" / "AB" / "preprocess"
FIG_DIR = WORK_DIR / "results" / "AB" / "figures"


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def finalize(adata, ages_label):
    """Trim to columns/fields downstream needs; re-center counts layer is already set.

    ages_label: "reference" or "query" (logging only; batch col is NOT overwritten).
    """
    adata = adata.copy()
    keep_obs = [c for c in [BATCH_COL, LABEL_COL, "age", "donor_id"] if c in adata.obs.columns]
    adata.obs = adata.obs[keep_obs].copy()
    adata.obs[BATCH_COL] = adata.obs[BATCH_COL].astype("category").cat.remove_unused_categories()
    # Keep only re-centered spatial coords in obsm; drop PCA/UMAP/latent
    adata.obsm = {SPATIAL_DST_KEY: adata.obsm[SPATIAL_SRC_KEY].copy()}
    adata.uns = {}     # cross-env compatibility
    adata.varm = {}
    adata.obsp = {}
    log.info(f"Finalized {ages_label}: {adata.shape}, "
             f"batches={adata.obs[BATCH_COL].nunique()}, X max={adata.X.max():.2f}")
    return adata


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    matplotlib.use("Agg")
    plt.rcParams.update({
        "font.family": "Helvetica",
        "pdf.fonttype": 42,
    })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(OUT_DIR / "preprocess_AB.log", mode="w"),
        ],
    )
    global log
    log = logging.getLogger(__name__)

    # Load source atlas
    log.info(f"Loading {DATA_PATH}")
    adata = ad.read_h5ad(DATA_PATH)
    log.info(f"Full data: {adata.shape}, ages={sorted(adata.obs['age'].astype(str).unique())}")

    # Restore raw counts to .X (source .X is a denormalized representation with negatives)
    log.info("Restoring raw counts (.raw.X -> .X)")
    adata.X = sp.csr_matrix(adata.raw.X)
    adata.layers["counts"] = adata.X.copy()

    # Gene symbols as var index (source index is Ensembl IDs; feature_name is categorical
    # in the atlas, so cast to str to get an object-dtype index matching other datasets)
    if GENE_SYMBOL_COL in adata.var.columns:
        adata.var.index = adata.var[GENE_SYMBOL_COL].astype(str).to_numpy()
        adata.var.index.name = GENE_SYMBOL_COL
        dup = adata.var.index.duplicated().sum()
        if dup:
            log.warning(f"{dup} duplicated gene symbols — keeping first occurrence")
            adata = adata[:, ~adata.var.index.duplicated()].copy()
        adata.var = adata.var[[]]  # drop annotation columns; keep symbol index only
    log.info(f"var index: {list(adata.var.index[:5])} ... ({adata.n_vars} genes)")

    # Filter cells/genes (matches notebook QC)
    log.info(f"filter_cells(min_counts={MIN_COUNTS}), filter_genes(min_cells={MIN_CELLS})")
    sc.pp.filter_cells(adata, min_counts=MIN_COUNTS)
    sc.pp.filter_genes(adata, min_cells=MIN_CELLS)
    log.info(f"After QC: {adata.shape}")

    # Normalize + log1p (counts layer preserves raw counts)
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    log.info(f"Normalized: X max={adata.X.max():.2f}, counts layer max={adata.layers['counts'].max():.2f}")

    # Build batch = donor_id-slice_N (notebook convention)
    adata.obs[BATCH_COL] = (
        adata.obs["donor_id"].astype(str) + "-slice_" + adata.obs["slice"].astype(str)
    ).astype("category")

    # Split by age
    age = adata.obs["age"].astype(str)
    adata_ref = adata[age.isin(REF_AGES)].copy()
    adata_query = adata[age.isin(QUERY_AGES)].copy()
    del adata
    log.info(f"Reference ({REF_AGES}): {adata_ref.shape}")
    log.info(f"Query ({QUERY_AGES}): {adata_query.shape}")

    # Label stats
    log.info(f"Ref labels ({LABEL_COL}): {adata_ref.obs[LABEL_COL].value_counts().to_dict()}")
    log.info(f"Query labels ({LABEL_COL}): {adata_query.obs[LABEL_COL].value_counts().to_dict()}")

    # Query-only labels (tissues absent from reference — excluded from metrics)
    ref_labels = set(adata_ref.obs[LABEL_COL].astype(str).unique())
    query_labels = set(adata_query.obs[LABEL_COL].astype(str).unique())
    query_only_labels = sorted(query_labels - ref_labels)
    if query_only_labels:
        log.info(f"Query-only labels (excluded from metrics): {query_only_labels}")
    else:
        log.info("No query-only labels")

    # Finalize each side (trim obs/obsm, keep counts layer)
    adata_ref = finalize(adata_ref, "reference")
    adata_query = finalize(adata_query, "query")

    # Save
    log.info(f"Saving to {OUT_DIR}")
    adata_ref.write_h5ad(OUT_DIR / "adata_ref.h5ad")
    adata_query.write_h5ad(OUT_DIR / "adata_query.h5ad")

    # Metadata for downstream scripts
    metadata = {
        "query_only_labels": query_only_labels,
        "label_col": LABEL_COL,
        "batch_col": BATCH_COL,
        "shared_genes_count": int(adata_ref.n_vars),
        "species": SPECIES,
        "ref_ages": REF_AGES,
        "query_ages": QUERY_AGES,
    }
    with open(OUT_DIR / "preprocess_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Spatial plots (tissue regions on re-centered coords)
    log.info("Generating spatial plots...")
    for adata, fname, title in [
        (adata_ref, "spatial_ref.pdf", f"Reference (young {','.join(REF_AGES)})"),
        (adata_query, "spatial_query.pdf", f"Query (aged {','.join(QUERY_AGES)})"),
    ]:
        fig, ax = plt.subplots(1, 1, figsize=(4, 4))
        sc.pl.spatial(adata, color=LABEL_COL, spot_size=SPOT_SIZE, title=title, ax=ax, show=False)
        fig.savefig(FIG_DIR / fname, dpi=300, bbox_inches="tight")
        plt.close(fig)

    log.info("Done.")


if __name__ == "__main__":
    main()
