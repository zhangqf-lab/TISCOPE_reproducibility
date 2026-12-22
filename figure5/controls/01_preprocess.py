#!/usr/bin/env python
"""
01_preprocess.py - Build the MOSTA+LISTA query object for TISCOPE projection.

Loads the two spatial query datasets (MOSTA mouse-brain cell-bin and LISTA
mouse-liver Stereo-seq), harmonizes their metadata, concatenates them, then
runs the standard scanpy filter + normalize + log1p. Output is the query
AnnData consumed by 02_project.py.

Mirrors 4_MOSTA_LISTA_v2.ipynb (cells 4-13).

Usage:
    conda run -n tiscope python 01_preprocess.py
"""

import logging
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc

# ----------------------------------------------------------------------------
# Config (source data lives outside the repo; outputs stay under results/)
# ----------------------------------------------------------------------------
LISTA_PATH = "../../../data/external/figure5/LISTA/All_stage_expression_stereo-seq.h5ad"
MOSTA_PATH = "../../../data/external/figure5/MOSTA/Mouse_brain_cell_bin.h5ad"

WORK_DIR = Path(__file__).resolve().parent
RESULTS_DIR = WORK_DIR / "results"
OUT_PATH = RESULTS_DIR / "adata_MOSTA_LISTA_all.h5ad"

MIN_COUNTS_PER_CELL = 50
MIN_CELLS_PER_GENE = 10
TARGET_SUM = 1e4

DATASET_KEYS = ["MOSTA", "LISTA"]  # concat order, matches the original notebook


def setup():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(RESULTS_DIR / "01_preprocess.log", mode="w")],
    )


def load_lista(path):
    """LISTA liver Stereo-seq: slice<-Sample, region<-annotation, spatial as ndarray."""
    adata = sc.read(path)
    adata.obs["slice"] = adata.obs["Sample"].copy()
    adata.obs["region"] = adata.obs["annotation"].copy()
    adata.obsm["spatial"] = np.asarray(adata.obsm["spatial"])  # was a DataFrame in the raw file
    return adata


def load_mosta(path):
    """MOSTA brain cell-bin: X must be raw counts (raw X kept in the 'expr' layer)."""
    adata = sc.read(path)
    adata.obs["region"] = adata.obs["annotation"].copy()
    adata.obs["slice"] = "Mouse_brain_cell_bin"
    adata.layers["expr"] = adata.X.copy()  # keep incoming (non-count) matrix 2026-08-12
    adata.X = adata.layers["counts"].copy()  # X = raw counts, consistent with LISTA
    return adata


def main():
    setup()
    log = logging.getLogger(__name__)

    log.info("Loading LISTA query ...")
    adata_lista = load_lista(LISTA_PATH)
    log.info(f"  LISTA: {adata_lista.shape}")

    log.info("Loading MOSTA query ...")
    adata_mosta = load_mosta(MOSTA_PATH)
    log.info(f"  MOSTA: {adata_mosta.shape}")

    # Concatenate; 'dataset' labels which source each cell came from
    adata = ad.concat(
        [adata_mosta, adata_lista], label="dataset", keys=DATASET_KEYS, index_unique="-"
    )
    adata.obs["batch"] = adata.obs["slice"].copy()  # slice id used as batch by TISCOPE
    log.info(f"Combined query: {adata.shape}")

    log.info("Filtering and normalizing ...")
    sc.pp.filter_cells(adata, min_counts=MIN_COUNTS_PER_CELL)
    sc.pp.filter_genes(adata, min_cells=MIN_CELLS_PER_GENE)
    sc.pp.normalize_total(adata, target_sum=TARGET_SUM)
    sc.pp.log1p(adata)
    log.info(f"After filtering: {adata.shape}")

    adata.write_h5ad(OUT_PATH)
    log.info(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
