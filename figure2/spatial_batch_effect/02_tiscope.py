#!/usr/bin/env python
"""
02_tiscope.py - TISCOPE integration under deformation / partial overlap.

Training only: applies the experiment's perturbation to the base pair, runs
TISCOPE_integration, and saves each run under tiscope_runs/<run>/
(adata.h5ad + model.pt, written by TISCOPE itself). Evaluation and figures are
decoupled (04_evaluate.py / 05_plot.py), 2026-11-24.

Usage (tiscope env):
    python 02_tiscope.py --dataset heart_merfish --experiment partial [--gpu 4]
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import anndata as ad

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    get_dataset, get_experiment, sweep_values_for, run_name, TISCOPE_KWARGS,
    TISCOPE_SRC, SLICE_COL,
)
from perturbations import perturb_pair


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


def main():
    parser = argparse.ArgumentParser(description="TISCOPE robustness training")
    parser.add_argument("--dataset", required=True, choices=["sagittal3", "heart_merfish"])
    parser.add_argument("--experiment", required=True, choices=["deformation", "partial"])
    parser.add_argument("--gpu", type=int, default=None, help="GPU ID (auto-detect if not set)")
    parser.add_argument("--values", type=float, nargs="+", default=None,
                        help="sweep values to run (default: all from config)")
    args = parser.parse_args()

    ds_cfg = get_dataset(args.dataset)
    exp_cfg = get_experiment(args.experiment)
    exp_dir = ds_cfg["results_dir"] / args.experiment
    exp_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(exp_dir / "02_tiscope.log", mode="w")],
    )
    log = logging.getLogger(__name__)

    gpu = args.gpu if args.gpu is not None else find_free_gpu(log)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    with open(exp_dir / "preprocess_metadata.json") as f:
        meta = json.load(f)
    values = args.values if args.values is not None else sweep_values_for(
        args.experiment, exp_cfg, "tiscope")
    log.info(f"Dataset: {ds_cfg['name']}, experiment: {args.experiment}, GPU: {gpu}, "
             f"values: {values}")

    base_path = exp_dir / "base_pair.h5ad"
    log.info(f"Loading {base_path}")
    base = ad.read_h5ad(base_path)
    log.info(f"Base: {base.shape}")

    for v in values:
        name = run_name(args.experiment, v)
        log.info(f"=== {name} ===")
        adata = perturb_pair(base, args.experiment, v, exp_cfg)
        log.info(f"  Perturbed pair: {adata.shape}")

        tiscope_dir = exp_dir / "tiscope_runs" / name
        tiscope_dir.mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(TISCOPE_SRC))  # after CUDA_VISIBLE_DEVICES is set
        from tiscope.function import TISCOPE_integration
        adata = TISCOPE_integration(
            adata=adata,
            slice_name=SLICE_COL,
            batch_name=SLICE_COL,
            GPU=0,  # CUDA_VISIBLE_DEVICES remaps to device 0
            outdir=str(tiscope_dir),
            **TISCOPE_KWARGS,
        )
        log.info(f"  Saved {tiscope_dir}/adata.h5ad")

    log.info("Done. Evaluate with 04_evaluate.py --source tiscope.")


if __name__ == "__main__":
    main()
