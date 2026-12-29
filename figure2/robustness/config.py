"""Datasets, perturbation grids, training settings and saved runs."""
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = WORK_DIR / "results"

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
    "../../../data/nichecompass/gene_annotations/human_mouse_gene_orthologs.csv"
)
ORTHOLOGS_HUMAN_COL = "Gene name"
ORTHOLOGS_MOUSE_COL = "Mouse gene name"

DATASETS = {
    "sagittal3": dict(
        data_path=WORK_DIR / "../../../data/figure2/sagittal3.h5ad",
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
        data_path=Path("../../../data/inputs/overall_heart_counts_merfish.h5ad"),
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
        grid_num=2,
        tps_alpha=0.1,
    ),
    "partial": dict(
        overlay_ratios=[1.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        nc_overlay_ratios=[1.0, 0.2, 0.5, 0.9],        # NicheCompass subset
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
    gp_data_dir="../../../data/nichecompass/gene_programs",
    ga_data_dir="../../../data/nichecompass/gene_annotations",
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


RUN_SOURCES = {
    "tiscope": dict(
        runs_dir="tiscope_runs",
        run_adata="adata.h5ad",
        latent_key="latent",
        out_root=".",
        summary_path=Path("metrics") / "summary_metrics_tiscope.csv",
    ),
    "nichecompass": dict(
        runs_dir=Path("nichecompass") / "model",
        run_adata="reference_query/adata.h5ad",
        latent_key="nichecompass_latent",
        out_root="nichecompass",
        summary_path=Path("nichecompass") / "summary_metrics.csv",
    ),
}
