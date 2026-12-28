import os

TASK_DIR = os.path.dirname(os.path.abspath(__file__))

# published inputs (whole-atlas normalization, ref 4wk+24wk / query 90wk)
CONTROL_PROJ = os.path.join(TASK_DIR, "results/full_model/adata_projection.h5ad")
CONTROL_MODEL = os.path.join(TASK_DIR, "results/full_model/model.pt")

# extracted splits (X, obs, obsm["spatial"] only)
REF_H5AD = os.path.join(TASK_DIR, "../../../data/figure2/ablation", "ref.h5ad")
QUERY_H5AD = os.path.join(TASK_DIR, "../../../data/figure2/ablation", "query.h5ad")

RESULTS_DIR = os.path.join(TASK_DIR, "results")
LOGS_DIR = os.path.join(TASK_DIR, "logs")

# TISCOPE_integration / TISCOPE_projection settings, as in the legacy notebooks
TRAIN_PARAMS = dict(
    slice_name="batch",
    batch_name="batch",
    k=10,
    batch_size=4096,
    seed=3407,
    epoch=1000,
    lr=0.003,
    patience=10,
    num_heads=6,
    knn_corrected=True,
    slice_inference=True,
    infer_device="cpu",
    verbose=False,
)
# loss weight alpha (graph term); beta stays at the package default 20
ALPHA_FULL = 0.1
ALPHA_NO_RECON = 1.0  # (1 - alpha) * recon -> 0: reconstruction disabled

# Refit full, no-DNG and no-reconstruction variants. Reuse the new full weights for DNG inference.
VARIANTS = {
    "full_model": {"mode": "train", "train": "full"},
    "training_wo_dng": {"mode": "train", "train": "no_dng"},
    "training_wo_recon": {"mode": "train", "train": "no_recon"},
    "inference_w_dng": {"mode": "inference_w_dng"},
}

# projection (ref+query) adata per slug and the variant's latent key in it
PROJ_H5AD = {
    "full_model": CONTROL_PROJ,
    "training_wo_dng": os.path.join(RESULTS_DIR, "training_wo_dng", "adata_projection.h5ad"),
    "training_wo_recon": os.path.join(RESULTS_DIR, "training_wo_recon", "adata_projection.h5ad"),
    "inference_w_dng": os.path.join(RESULTS_DIR, "inference_w_dng", "adata_projection.h5ad"),
}

# emb_key of the variant latent in the projection adata
EMB_KEY = {s: ("latent_w_DNG" if s == "inference_w_dng" else "latent") for s in VARIANTS}

# Variants included in the integration and transfer comparison.
COMPARISON = {
    "full_model": "TISCOPE",
    "inference_w_dng": "TISCOPE_id",
    "training_wo_dng": "TISCOPE_nd",
}
