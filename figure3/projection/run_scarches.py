"""scArches + scVI integration + projection on Brain Aging Spatial Atlas (MERFISH).

Non-spatial baseline for TISCOPE manuscript.
Environment: scarches (conda activate scarches)

Usage:
    python run_scarches.py [--gpu 0] [--seed 1]
    --seed S sets global torch/numpy/random RNGs before each training stage
    (scVI has no native seed hook) and writes to results/AB/scarches/seed<S>/
    (3-seed stability runs, same convention as 02/03 pipelines). Default
    (no --seed): unseeded canonical single run at results/AB/scarches/.
"""

import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gpu", type=int, default=0, help="CUDA device index")
parser.add_argument(
    "--seed",
    type=int,
    default=None,
    help="Random seed (global torch/numpy/random before each training stage). "
         "When set, outputs go to results/AB/scarches/seed<seed>/. "
         "Default (None): unseeded canonical single run.",
)
args = parser.parse_args()

import os
import random

os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

import warnings

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=UserWarning)

import json

import numpy as np
import scanpy as sc
import torch
from scipy import sparse as sp
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

import scarches as sca

torch.set_printoptions(precision=3, sci_mode=False, edgeitems=7)

DATA_DIR = "../../../data/inputs"
OUT_DIR = (
    "."
    f"/results/AB/scarches{'' if args.seed is None else f'/seed{args.seed}'}"
)

condition_key = "batch"  # slice identifier as batch/condition key


def set_seed(seed):
    """Set global RNG seeds before each training stage (03_nichecompass convention)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Global RNG seeds set to {seed}")


def remove_sparsity(adata):
    """Convert sparse X to dense. Replaces scarches deprecated remove_sparsity."""
    if sp.issparse(adata.X):
        adata = adata.copy()
        adata.X = adata.X.toarray()
    return adata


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
source_adata = adata_full[adata_full.obs.age.isin(["4wk", "24wk"])].copy()
target_adata = adata_full[~adata_full.obs.age.isin(["4wk", "24wk"])].copy()
del adata_full

# scVI expects raw counts in .X
source_adata.X = sp.csr_matrix(source_adata.layers["counts"])
target_adata.X = sp.csr_matrix(target_adata.layers["counts"])

# Convert sparse → dense (required by scarches)
source_adata = remove_sparsity(source_adata)
target_adata = remove_sparsity(target_adata)

print(f"Reference: {source_adata.shape}, Query: {target_adata.shape}")

# ── 2. scVI reference model training ──────────────────────────────────────────
print("Training scVI reference model...")
ref_dir = f"{OUT_DIR}/reference"
os.makedirs(ref_dir, exist_ok=True)
if args.seed is not None:
    set_seed(args.seed)

sca.models.SCVI.setup_anndata(source_adata, batch_key=condition_key)

vae = sca.models.SCVI(
    source_adata,
    n_layers=2,
    encode_covariates=True,
    deeply_inject_covariates=False,
    use_layer_norm="both",
    use_batch_norm="none",
)
vae.train()

ref_model_path = f"{ref_dir}/ref_model"
vae.save(ref_model_path, overwrite=True)

# ── 3. Reference latent + clustering evaluation ───────────────────────────────
print("Evaluating clustering...")
reference_latent = sc.AnnData(vae.get_latent_representation())
reference_latent.obs["tissue"] = source_adata.obs["tissue"].values
reference_latent.obs["batch"] = source_adata.obs[condition_key].values
reference_latent.obs["age"] = source_adata.obs["age"].values

n_tissue_types = source_adata.obs["tissue"].nunique()

sc.pp.neighbors(
    reference_latent, n_neighbors=20, n_pcs=10, random_state=42, key_added="scVI"
)
sc.tl.umap(reference_latent, random_state=42, neighbors_key="scVI")

getNClusters(
    reference_latent,
    n_cluster=n_tissue_types,
    method="louvain",
    neighbors_key="scVI",
)

metrics = {
    "ARI": adjusted_rand_score(
        reference_latent.obs["louvain"], reference_latent.obs["tissue"]
    ),
    "AMI": adjusted_mutual_info_score(
        reference_latent.obs["louvain"], reference_latent.obs["tissue"]
    ),
    "NMI": normalized_mutual_info_score(
        reference_latent.obs["louvain"], reference_latent.obs["tissue"]
    ),
}
print("scArches/scVI reference clustering metrics:", metrics)

with open(f"{OUT_DIR}/clustering_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

reference_latent.write(f"{ref_dir}/adata_ref_latent.h5ad")

# ── 4. scArches surgery on query ──────────────────────────────────────────────
print("Running scArches surgery on query...")
model = sca.models.SCVI.load_query_data(
    target_adata,
    ref_model_path,
    freeze_dropout=True,
)
if args.seed is not None:
    set_seed(args.seed)
model.train(max_epochs=200, plan_kwargs=dict(weight_decay=0.0))

# ── 5. Combined latent (ref + query) ──────────────────────────────────────────
print("Computing combined latent representation...")
adata_combined = source_adata.concatenate(
    target_adata, batch_key="split", index_unique=None
)
full_latent = sc.AnnData(model.get_latent_representation(adata=adata_combined))
full_latent.obs_names = adata_combined.obs_names.copy()
full_latent.obs["tissue"] = adata_combined.obs["tissue"].values
full_latent.obs["batch"] = adata_combined.obs[condition_key].values
full_latent.obs["age"] = adata_combined.obs["age"].values
full_latent.obs["projection"] = (
    adata_combined.obs["split"].map({"0": "reference", "1": "query"}).values
)

sc.pp.neighbors(full_latent, n_neighbors=20, n_pcs=10, random_state=42, key_added="scVI")
sc.tl.umap(full_latent, random_state=42, neighbors_key="scVI")

proj_dir = f"{OUT_DIR}/projection"
os.makedirs(proj_dir, exist_ok=True)
model.save(f"{proj_dir}/surgery_model", overwrite=True)
full_latent.write(f"{proj_dir}/adata_combined.h5ad")

print("scArches/scVI projection complete.")
print("Combined shape:", full_latent.shape)
print("Projection labels:", full_latent.obs["projection"].value_counts().to_dict())
