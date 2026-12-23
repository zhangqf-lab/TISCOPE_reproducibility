#!/usr/bin/env python
"""
02_tiscope_pipeline.py - TISCOPE integration on reference + projection of query.

Usage:
    conda run -n tiscope python 02_tiscope_pipeline.py --config configs/AB.yaml [--gpu GPU_ID]
"""

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

import anndata as ad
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to dataset YAML config")
    parser.add_argument("--gpu", type=int, default=None, help="GPU ID (default: auto-detect)")
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for TISCOPE training (passed to TISCOPE_integration/projection). "
             "When set, outputs go to results/<name>/tiscope/seed<seed>. "
             "Default (None): TISCOPE default seed, results/<name>/tiscope/.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds = cfg["dataset"]
    tc = cfg["methods"]["tiscope"]

    name = ds["name"]
    batch_col = ds.get("batch_col", "batch")

    work_dir = Path(__file__).resolve().parent
    data_dir = work_dir / "results" / name / "preprocess"
    tiscope_root = work_dir / "results" / name / "tiscope"
    out_dir = tiscope_root if args.seed is None else tiscope_root / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    # seed kwarg forwarded to TISCOPE functions only when --seed is given; otherwise the
    # library default (3407) is used, preserving behavior for single-seed datasets.
    seed_kwarg = {"seed": args.seed} if args.seed is not None else {}

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(out_dir / "02_tiscope_pipeline.log", mode="w"),
        ],
    )
    global log
    log = logging.getLogger(__name__)

    # GPU
    gpu_id = args.gpu if args.gpu is not None else find_free_gpu()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch_gpu = 0

    # Import TISCOPE (after setting CUDA_VISIBLE_DEVICES)
    from tiscope import TISCOPE_integration, TISCOPE_projection

    # Load preprocessed data
    log.info("Loading preprocessed data...")
    adata_ref = ad.read_h5ad(data_dir / "adata_ref.h5ad")
    adata_query = ad.read_h5ad(data_dir / "adata_query.h5ad")
    log.info(f"Reference: {adata_ref.shape}, Query: {adata_query.shape}")
    log.info(f"Shared genes: {adata_ref.n_vars}")

    adata_ref.obs[batch_col] = adata_ref.obs[batch_col].astype("category")
    adata_query.obs[batch_col] = adata_query.obs[batch_col].astype("category")

    # Step 1: Train TISCOPE on reference
    log.info("=== TISCOPE Integration (reference training) ===")
    adata_ref = TISCOPE_integration(
        adata=adata_ref,
        slice_name=batch_col,
        batch_name=batch_col,
        k=tc.get("k", 10),
        epoch=tc.get("epoch", 1000),
        lr=tc.get("lr", 0.003),
        patience=tc.get("patience", 10),
        num_heads=tc.get("num_heads", 6),
        knn_corrected=tc.get("knn_corrected", True),
        GPU=torch_gpu,
        outdir=str(out_dir),
        **seed_kwarg,
    )
    log.info(f"Reference latent shape: {adata_ref.obsm['latent'].shape}")

    # Step 2: Project query onto reference
    log.info("=== TISCOPE Projection (query mapping) ===")
    adata_combined = TISCOPE_projection(
        adata=adata_query,
        adata_ref=adata_ref,
        slice_name=batch_col,
        batch_name=batch_col,
        k=tc.get("k", 10),
        num_heads=tc.get("num_heads", 6),
        model_path=str(out_dir),
        outdir=str(out_dir),
        outfile="adata_projection.h5ad",
        **seed_kwarg,
    )
    log.info(f"Combined shape: {adata_combined.shape}")
    log.info(f"Combined latent shape: {adata_combined.obsm['latent'].shape}")
    log.info(f"Projection column values: {adata_combined.obs['projection'].value_counts().to_dict()}")
    log.info("Done.")


if __name__ == "__main__":
    main()
