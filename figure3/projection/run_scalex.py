"""SCALEX integration + projection on Brain Aging Spatial Atlas (MERFISH).

Non-spatial baseline for TISCOPE manuscript.
Environment: tiscope (conda activate tiscope)

Usage:
    python run_scalex.py [--gpu 0] [--seed 1]
    --seed S trains with seed S and writes to results/AB/scalex/seed<S>/
    (3-seed stability runs, same convention as 02/03 pipelines). Default
    (no --seed): canonical single run (seed 3407) at results/AB/scalex/.
"""

import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gpu", type=int, default=0, help="CUDA device index")
parser.add_argument(
    "--seed",
    type=int,
    default=None,
    help="Random seed (passed to SCALEX seed= for both stages). When set, "
         "outputs go to results/AB/scalex/seed<seed>/. Default (None): "
         "canonical single run with seed 3407.",
)
args = parser.parse_args()

import os

os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

import sys
import warnings

warnings.filterwarnings("ignore")

import json

import scanpy as sc
from scipy import sparse as sp
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

# SCALEX is not installed -- add to sys.path
sys.path.insert(
    0, "./SCALEX"
)
from scalex import SCALEX

DATA_DIR = "../../../data/inputs"
SEED = 3407 if args.seed is None else args.seed  # canonical single run = 3407
OUT_DIR = (
    "."
    f"/results/AB/scalex{'' if args.seed is None else f'/seed{args.seed}'}"
)


# ── Helper ─────────────────────────────────────────────────────────────────────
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
):
    """Binary search for Louvain/Leiden resolution yielding target n_clusters."""
    this_min, this_max = float(range_min), float(range_max)
    for _ in range(max_steps):
        res = (this_min + this_max) / 2
        key = method if key_added is None else key_added
        (sc.tl.louvain if method == "louvain" else sc.tl.leiden)(
            adata,
            resolution=res,
            key_added=key,
            random_state=random_state,
            neighbors_key=neighbors_key,
        )
        n = adata.obs[key].nunique()
        if n > n_cluster:
            this_max = res
        elif n < n_cluster:
            this_min = res
        else:
            return res
    return res


# ── 1. Load data ───────────────────────────────────────────────────────────────
print("Loading data...")
adata_full = sc.read_h5ad(f"{DATA_DIR}/BrainAgingSpatialAtlas_counts_MERFISH.h5ad")
adata_ref = adata_full[adata_full.obs.age.isin(["4wk", "24wk"])].copy()
adata_query = adata_full[~adata_full.obs.age.isin(["4wk", "24wk"])].copy()

# Raw counts in .X -- SCALEX does its own normalize_total + log1p internally
adata_ref.X = sp.csr_matrix(adata_ref.layers["counts"])
adata_query.X = sp.csr_matrix(adata_query.layers["counts"])
del adata_full

print(f"Reference: {adata_ref.shape}, Query: {adata_query.shape}")

# ── 2. SCALEX integration on reference ─────────────────────────────────────────
print("Running SCALEX integration...")
ref_dir = f"{OUT_DIR}/reference"

adata_ref = SCALEX(
    adata_ref,  # pass AnnData directly, not wrapped in a list
    batch_name="batch",
    profile="RNA",
    min_features=1,  # do not filter cells (only 374 genes in MERFISH)
    min_cells=1,  # do not filter genes
    n_top_features=None,  # let default (2000) select all 374 genes
    batch_size=64,
    lr=2e-4,
    max_iteration=30000,
    seed=SEED,
    gpu=0,
    outdir=ref_dir,
    ignore_umap=True,  # skip slow internal UMAP; evaluation script computes its own
    verbose=True,
    show=False,
)

# adata_ref now has obsm['latent'] (10-dim) and obsm['X_scalex_umap']

# ── 3. Clustering evaluation ──────────────────────────────────────────────────
print("Evaluating clustering...")
n_tissue_types = adata_ref.obs["tissue"].nunique()

sc.pp.neighbors(
    adata_ref,
    n_neighbors=20,
    n_pcs=10,
    use_rep="latent",
    random_state=42,
    key_added="SCALEX",
)
getNClusters(
    adata_ref,
    n_cluster=n_tissue_types,
    method="louvain",
    neighbors_key="SCALEX",
)

metrics = {
    "ARI": adjusted_rand_score(adata_ref.obs["louvain"], adata_ref.obs["tissue"]),
    "AMI": adjusted_mutual_info_score(adata_ref.obs["louvain"], adata_ref.obs["tissue"]),
    "NMI": normalized_mutual_info_score(adata_ref.obs["louvain"], adata_ref.obs["tissue"]),
}
print("SCALEX reference clustering metrics:", metrics)

with open(f"{OUT_DIR}/clustering_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# ── 4. SCALEX projection on query ─────────────────────────────────────────────
print("Running SCALEX projection...")
proj_dir = f"{OUT_DIR}/projection"

adata_proj = SCALEX(
    adata_query,
    projection=ref_dir,
    repeat=False,
    batch_name="batch",
    profile="RNA",
    min_features=1,
    min_cells=1,
    seed=SEED,
    gpu=0,
    outdir=proj_dir,
    name="90wk",
    ignore_umap=True,  # skip slow internal UMAP; evaluation script computes its own
    verbose=True,
    show=False,
)

print("Projection complete. Shape:", adata_proj.shape)
print("Projection labels:", adata_proj.obs["projection"].value_counts().to_dict())
