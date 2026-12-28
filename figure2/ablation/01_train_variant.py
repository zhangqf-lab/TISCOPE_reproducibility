"""Train one ablation variant on the published-normalized reference X.

Usage: tiscope env python -I 01_train_variant.py --slug full_model --gpu 2
Writes results/<slug>/{adata.h5ad, model.pt} via the package pipeline
(2026-10-15).
"""

import argparse
import os
import sys

import scanpy as sc

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TASK_DIR)
import config  # noqa: E402

from tiscope import TISCOPE_integration  # noqa: E402

from integration_no_dng import TISCOPE_integration_noDNG  # noqa: E402

TRAIN_MODE = {
    "full": lambda **kw: TISCOPE_integration(alpha=config.ALPHA_FULL, **kw),
    "no_dng": lambda **kw: TISCOPE_integration_noDNG(alpha=config.ALPHA_FULL, **kw),
    "no_recon": lambda **kw: TISCOPE_integration(alpha=config.ALPHA_NO_RECON, **kw),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slug", required=True, choices=list(config.VARIANTS))
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    variant = config.VARIANTS[args.slug]
    assert variant["mode"] == "train", f"{args.slug} is not a training variant"

    adata = sc.read_h5ad(config.REF_H5AD)
    print(f"reference: {adata.shape}")

    outdir = os.path.join(config.RESULTS_DIR, args.slug)
    os.makedirs(outdir, exist_ok=True)
    TRAIN_MODE[variant["train"]](
        adata=adata,
        GPU=args.gpu,
        outdir=outdir,
        **config.TRAIN_PARAMS,
    )


if __name__ == "__main__":
    main()
