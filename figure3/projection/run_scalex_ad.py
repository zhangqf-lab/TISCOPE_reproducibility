"""SCALEX integration + projection on AD mouse brain STARmap.

Non-spatial baseline for TISCOPE manuscript; AD counterpart of
run_scalex.py (2026-08-30). Split by batch, control ref -> disease query
(beta_sensitivity/common.py "ad_mouse"): ref = 9707/11351/9735/9498,
query = 9494/11346/9723_2/9723. Raw counts from layers["counts"] of
adata_ADmouse_counts.h5ad. n_top_features = full panel (2766 genes), the
run_scalex.py convention where all panel genes are kept.
Environment: tiscope (conda activate tiscope)
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # pick a free GPU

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

DATA_PATH = "../../../data/inputs/adata_ADmouse_counts.h5ad"
OUT_DIR = "./results/AD/scalex"

REF_BATCHES = ["ADmouse_9707_brain", "ADmouse_11351_brain",
               "ADmouse_9735_brain", "ADmouse_9498_brain"]      # control
QUERY_BATCHES = ["ADmouse_9494_brain", "ADmouse_11346_brain",
                 "ADmouse_9723_2_brain", "ADmouse_9723_brain"]  # disease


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
adata_full = sc.read_h5ad(DATA_PATH)
adata_ref = adata_full[adata_full.obs.batch.isin(REF_BATCHES)].copy()
adata_query = adata_full[adata_full.obs.batch.isin(QUERY_BATCHES)].copy()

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
    min_features=1,  # do not filter cells (targeted STARmap panel)
    min_cells=1,  # do not filter genes
    n_top_features=int(adata_ref.shape[1]),  # keep the full gene panel
    batch_size=64,
    lr=2e-4,
    max_iteration=30000,
    seed=3407,
    gpu=0,
    outdir=ref_dir,
    ignore_umap=True,  # skip slow internal UMAP; evaluation script computes its own
    verbose=True,
    show=False,
)

# adata_ref now has obsm['latent'] (10-dim)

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
    seed=3407,
    gpu=0,
    outdir=proj_dir,
    name="disease",
    ignore_umap=True,  # skip slow internal UMAP; evaluation script computes its own
    verbose=True,
    show=False,
)

print("Projection complete. Shape:", adata_proj.shape)
print("Projection labels:", adata_proj.obs["projection"].value_counts().to_dict())
