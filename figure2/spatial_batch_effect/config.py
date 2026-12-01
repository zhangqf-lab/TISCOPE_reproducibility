"""config.py - Datasets, experiment grids, hyperparameters, and shared helpers
for the spatial_batch_effect task.

Merged from ../deformation (TPS deformation robustness) and ../partial_alignment
(partial-overlap robustness), 2026-11-23. Every dataset x experiment produces a
standardized two-slice base pair:
  obs[slice]   : categorical {"slice_0" (labels transferred FROM), "slice_1" (TO)}
  obs[label_col]: categorical transfer label
  obsm[spatial]: 2D coordinates (the coordinates that get perturbed)
  X            : normalized + log1p; raw counts in layers["counts"]

Results layout (02-06 read paths from here, no hard-coded paths in scripts):
  results/<dataset>/<experiment>/{base_pair.h5ad, preprocess_metadata.json,
  tiscope_runs/<run>/, nichecompass/{model/<run>/, <run>/}, metrics/, figures/}

Evaluation protocol (confirmed 2026-11-23): kNN k=20 weights="distance"
(slice_0 -> slice_1); report *_all (all slice_1 cells) and *_shared (cells whose
true label occurs in slice_0) with _shared as the headline; F1 is always averaged
over the true labels of the evaluated cells (predicted labels outside that set
count as errors, never as extra F1 classes).
"""

from pathlib import Path

WORK_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = WORK_DIR / "results"

# TISCOPE package source (not pip-installed in the env; added to sys.path by 02)
TISCOPE_SRC = Path("/data3/ningweixi/projects/202604_rebuttal/TISCOPE/src")

# Standardized column names (identical for every dataset)
SLICE_COL = "slice"
SPATIAL_KEY = "spatial"
REF_SLICE = "slice_0"
QUERY_SLICE = "slice_1"

KNN_K = 20                # kNN label transfer, weights="distance" (published convention)
BASE_SEED = 42
NORMALIZE_TARGET = 10000

# Gene-ortholog table for mapping human -> mouse symbols (NicheCompass GPs are mouse)
ORTHOLOGS_PATH = (
    "/data1/ningweixi/HOME/projects/SPACEX-main/test_nichecompass/"
    "data/gene_annotations/human_mouse_gene_orthologs.csv"
)
ORTHOLOGS_HUMAN_COL = "Gene name"
ORTHOLOGS_MOUSE_COL = "Mouse gene name"

DATASETS = {
    "sagittal3": dict(
        data_path=WORK_DIR / "sagittal3.h5ad",
        label_col="Main_molecular_tissue_region",
        species="mouse",
        map_genes_to_mouse=False,
        normalized=True,             # X is already log1p
        # deformation base: split the 3D object into 2 halves along Z, use both
        deformation_acquire=dict(mode="split_z", spatial_key="spatial_raw",
                                 split_num=2, axis=2),
        # partial base: split into 4 z-slabs, take the middle two (adjacent,
        # near-identical xy footprints) - same construction as the old
        # partial_alignment task, 2026-11-23
        partial_acquire=dict(mode="split_z", spatial_key="spatial_raw",
                             split_num=4, axis=2, slice_indices=[1, 2]),
        partial_align=None,          # z-slabs share the xy projection frame
    ),
    "heart_merfish": dict(
        data_path=Path("/data2/liyuzhe/data/SPACEX/overall_heart_counts_merfish.h5ad"),
        label_col="communities",
        species="mouse",             # panel symbols are human; mapped for NicheCompass GPs
        map_genes_to_mouse=True,
        normalized=False,            # raw counts -> normalize + log1p in 01
        deformation_acquire=dict(mode="subset", col="sample_id",
                                 values=["R78_4C12", "R78_4C15"],
                                 ref="R78_4C12", query="R78_4C15"),
        partial_acquire=dict(mode="subset", col="sample_id",
                             values=["R78_4C12", "R78_4C15"],
                             ref="R78_4C12", query="R78_4C15"),
        # the two sections ship in translated frames (x-bboxes disjoint,
        # measured 2026-11-23); translate slice_1 so bbox min corners coincide
        partial_align="bbox",
    ),
}

EXPERIMENTS = {
    "deformation": dict(
        noise_scales=[0.0, 0.05, 0.1, 0.2, 0.5],
        nc_noise_scales=[0.0, 0.5],                     # NicheCompass subset (slow 3-stage)
        preview_noise_scales=[0.05, 0.1, 0.2, 0.5, 0.75, 1.0],
        grid_num=2,
        tps_alpha=0.1,
    ),
    "partial": dict(
        overlay_ratios=[1.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        nc_overlay_ratios=[1.0, 0.2, 0.5, 0.9],        # NicheCompass subset
        preview_ratios=[1.0, 0.2, 0.5, 0.9],
        crop_axis=1,                                    # crop along y
    ),
}

# TISCOPE_integration kwargs (identical to the old deformation/partial pipelines)
TISCOPE_KWARGS = dict(
    k=10, epoch=1000, lr=0.003, patience=10,
    num_heads=6, knn_corrected=True, seed=3407,
)

# NicheCompass config (identical to the old deformation/partial pipelines)
NICHECOMPASS_KWARGS = dict(
    gp_data_dir="/data1/ningweixi/HOME/projects/SPACEX-main/test_nichecompass/data/gene_programs",
    ga_data_dir="/data1/ningweixi/HOME/projects/SPACEX-main/test_nichecompass/data/gene_annotations",
    n_neighbors=4,
    n_epochs=400,
    n_epochs_all_gps=25,
    lr=0.001,
    lambda_edge_recon=500000.0,
    lambda_gene_expr_recon=300.0,
    lambda_l1_masked=0.0,
    lambda_l1_addon=30.0,
    edge_batch_size=2048,          # 265 GPs x ~150k cells need 2048 on 11GB GPUs
    n_sampled_neighbors=4,
    cat_covariates_embeds_nums=[3],
    active_gp_thresh_ratio=0.01,
)


def get_dataset(name):
    """Return a resolved dataset config with derived per-experiment paths."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(DATASETS)}")
    cfg = dict(DATASETS[name])
    cfg["name"] = name
    cfg["results_dir"] = RESULTS_ROOT / name
    return cfg


def get_experiment(name):
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment '{name}'. Available: {list(EXPERIMENTS)}")
    return dict(EXPERIMENTS[name])


def run_name(exp, value):
    """Condition name for a sweep value (0.0/1.0 -> baseline)."""
    if exp == "deformation":
        return "baseline" if value == 0.0 else f"deform_{value}"
    return "baseline" if value == 1.0 else f"overlay_{value}"


def sweep_values_for(exp, exp_cfg, method="tiscope"):
    if exp == "deformation":
        return list(exp_cfg["noise_scales"] if method == "tiscope" else exp_cfg["nc_noise_scales"])
    return list(exp_cfg["overlay_ratios"] if method == "tiscope" else exp_cfg["nc_overlay_ratios"])


def build_label_colors(categories):
    """One label -> one color for ALL figures of a dataset (heart: slices share
    only 11 of 13 labels; scanpy assigns palette slots per observed categories,
    which shifts colors between slices/conditions, 2026-08-24).

    Uses the scanpy default palettes (default_20 -> default_28 -> default_102,
    cycled) assigned by *sorted* label name: deterministic and identical across
    envs. Returned as a name-keyed dict for scanpy's `palette=`.
    """
    from scanpy.plotting.palettes import default_20, default_28, default_102

    cats = sorted(categories)
    n = len(cats)
    base = default_20 if n <= 20 else default_28 if n <= 28 else default_102
    return dict(zip(cats, [base[i % len(base)] for i in range(n)]))


def shared_label_eval(y_true, y_ref):
    """Restrict label-transfer metrics to labels present in BOTH slices
    (2026-08-24). Returns (shared_labels_sorted, cell_mask); the mask keeps
    query cells whose true label is shared."""
    import numpy as np
    shared = sorted(set(y_true) & set(y_ref))
    return shared, np.isin(y_true, shared)


# Saved integration runs consumed by 04 (evaluation) and 05 (plotting). Paths are
# relative to results/<dataset>/<experiment>/. NicheCompass run adatas are the
# saved reference_query combined objects; their X_umap is not derived from the nc
# latent, so UMAP is recomputed at plot time.
RUN_SOURCES = {
    "tiscope": dict(
        runs_dir="tiscope_runs",
        run_adata="adata.h5ad",
        latent_key="latent",
        out_root=".",
        summary_path=Path("metrics") / "summary_metrics_tiscope.csv",
        transferred_name="transferred_{run}.pdf",
        recompute_umap=False,
    ),
    "nichecompass": dict(
        runs_dir=Path("nichecompass") / "model",
        run_adata="reference_query/adata.h5ad",
        latent_key="nichecompass_latent",
        out_root="nichecompass",
        summary_path=Path("nichecompass") / "summary_metrics.csv",
        transferred_name="transferred_nc_{run}.pdf",
        recompute_umap=True,
        neighbors_key="nc_eval",
    ),
}
