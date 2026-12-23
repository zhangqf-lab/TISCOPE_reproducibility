"""Projection (label-transfer) evaluation: TISCOPE vs published baselines.

TISCOPE, NicheCompass, SCALEX and scArches/scVI projection adatas on the AB
and AD datasets, evaluated with the full
../common_projection_evaluation suite (tissue label only; the cell_type arm
was dropped 2026-08-24): KNN (k=20, weights=KNN_WEIGHTS) transfer
reference -> query in each method's obsm latent, i.e. accuracy / F1
(weighted, macro, micro) /
ARI / NMI plus the row-normalized confusion matrix, following the
cache-aware plot_AB_projection_multiseed.py pattern. TISCOPE + NicheCompass
adatas are published (published_adata_paths.txt); SCALEX + scArches were
run in this task (run_scalex{,_ad}.py, run_scarches{,_ad}.py).
tiscope env, CPU only.

Datasets / splits (beta_sensitivity/common.py + configs/AB.yaml):
  AB  Brain Aging Spatial Atlas MERFISH, 4wk+24wk ref -> 90wk query
      (184584/156978). NicheCompass was published on the full atlas
      (378918 cells, superset); its adata is subset to the TISCOPE cell
      set so every method is scored on identical cells.
  AD  AD mouse STARmap, split by batch: control ref -> disease query
      (35771/36394), label = tissue (4 regions).

Method-specific columns are normalized to the suite contract: NicheCompass
marks ref/query in obs["mapping_entity"] (copied to obs["projection"]) with
latent in obsm["nichecompass_latent"]; the latent-only scArches file gets
obsm["latent"] copied from X.

Outputs to projection_metrics/{AB,AD}/ with weights=distance, the published
KNN convention (uniform-weight variant dropped; its outputs were archived to
../_archive/ 2026-11-29; the _distance suffix was folded away in the
2026-11-29 layout unification):
  baseline_metrics.csv
  baseline_metrics_bar.pdf   (TISCOPE #8fc31f, NicheCompass #2ea7e0, SCALEX /
      scArches in grays)
  baseline_umaps_confusion.pdf  (rows = methods, UMAP by batch / tissue /
      ref-query + confusion, shared legend row)

A hidden .transfer_cache.npz per dataset stores confusion matrices and
label orders so later reruns can skip label transfer entirely.
"""

import os
import sys

# CPU only.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(TASK_DIR, ".."))
from common_projection_evaluation import (  # noqa: E402
    AB_TISSUE_ORDER,
    AB_TISSUE_PALETTE,
    apply_paper_style,
    ensure_umap,
    label_transfer_metrics,
    load_confusion_cache,
    load_metrics_csv,
    plot_grouped_bar,
    plot_umap_confusion_grid,
    save_confusion_cache,
)

BATCH_KEY = "batch"
LABEL_KEY = "tissue"
ENTITY_KEY = "projection"    # normalized ref/query column (suite contract)
NNBORS = 20                  # suite default
# KNN vote weights=distance (published convention, 2026-10-08); uniform-weight
# outputs archived to ../_archive/ 2026-11-29, distance is the standing setting
KNN_WEIGHTS = "distance"
RESULTS_ROOT = os.path.join(TASK_DIR, "projection_metrics")

# composite-grid UMAP columns: (panel-title suffix, obs column)
UMAP_COLS = [
    ("batch", BATCH_KEY),
    ("tissue", LABEL_KEY),
    ("ref / query", ENTITY_KEY),
]

REQUIRED_METRICS = {
    "acc",
    "f1_weighted",
    "f1_macro",
    "f1_micro",
    "ari",
    "nmi",
}

# per-method bar colors (2026-08-30): TISCOPE green, NicheCompass blue,
# non-spatial baselines in grays (figure color convention)
METHOD_COLORS = {
    "tiscope": "#8fc31f",
    "nichecompass": "#2ea7e0",
    "scalex": "#8f8f8f",
    "scarches": "#4f4f4f",
}

NC_AB_PATH = os.path.join(TASK_DIR, "results/AB/nichecompass/model/reference_query/adata.h5ad")
NC_AD_PATH = os.path.join(TASK_DIR, "results/AD/nichecompass/model/reference_query/adata.h5ad")

DATASETS = [
    {
        "slug": "AB",
        "methods": [
            {
                "slug": "tiscope",
                "name": "TISCOPE",
                "path": "results/AB/tiscope/adata_projection.h5ad",
                "emb_key": "latent",
            },
            {
                "slug": "nichecompass",
                "name": "NicheCompass",
                "path": NC_AB_PATH,
                "emb_key": "nichecompass_latent",
                "entity_key": "mapping_entity",
                # published on the full atlas; subset to the TISCOPE cells
                "subset_to": "tiscope",
            },
            {
                "slug": "scalex",
                "name": "SCALEX",
                "path": os.path.join(
                    TASK_DIR, "results/AB/scalex", "reference", "projection",
                    "90wk", "adata.h5ad",
                ),
                "emb_key": "latent",
            },
            {
                "slug": "scarches",
                "name": "scArches",
                "path": os.path.join(
                    TASK_DIR, "results/AB/scarches", "projection",
                    "adata_combined.h5ad",
                ),
                "emb_key": "latent",  # copied from X in load_method
            },
        ],
    },
    {
        "slug": "AD",
        "methods": [
            {
                "slug": "tiscope",
                "name": "TISCOPE",
                "path": "results/AD/tiscope/adata_projection.h5ad",
                "emb_key": "latent",
            },
            {
                "slug": "nichecompass",
                "name": "NicheCompass",
                "path": NC_AD_PATH,
                "emb_key": "nichecompass_latent",
                "entity_key": "mapping_entity",
            },
            {
                # run_scalex_ad.py output (projection=ref_dir -> ref_dir/projection/<name>)
                "slug": "scalex",
                "name": "SCALEX",
                "path": os.path.join(
                    TASK_DIR, "results/AD/scalex", "reference", "projection",
                    "disease", "adata.h5ad",
                ),
                "emb_key": "latent",
            },
            {
                "slug": "scarches",
                "name": "scArches",
                "path": os.path.join(
                    TASK_DIR, "results/AD/scarches", "projection",
                    "adata_combined.h5ad",
                ),
                "emb_key": "latent",  # copied from X in load_method
            },
        ],
    },
]


def load_method(m, loaded):
    """Read a method adata and normalize it to the suite contract: ref/query
    in obs["projection"], scArches latent from X, NicheCompass subset to the
    shared cell set (AB). loaded maps slug -> adata for subset_to lookup."""
    adata = sc.read_h5ad(m["path"])
    entity = m.get("entity_key", ENTITY_KEY)
    if entity != ENTITY_KEY:
        adata.obs[ENTITY_KEY] = adata.obs[entity].astype(str)

    if "latent" not in adata.obsm and m["emb_key"] == "latent":
        adata.obsm["latent"] = (
            adata.X.toarray() if hasattr(adata.X, "toarray") else np.array(adata.X)
        )
        print(f"Copied X to obsm['latent'] ({m['name']})")

    if "subset_to" in m:
        idx = loaded[m["subset_to"]].obs_names.intersection(adata.obs_names, sort=False)
        if len(idx) != loaded[m["subset_to"]].n_obs:
            raise ValueError("The comparison must cover the full TISCOPE evaluation cohort")
        adata = adata[idx].copy()
        print(f"Subset {m['name']} to {adata.shape[0]} cells "
              f"of {m['subset_to']}")

    print(f"Loaded {m['path']}: {adata.shape}")
    return adata


def run_dataset(d):
    """Full suite on one dataset: per-method label transfer (or cache hit) +
    UMAP grid rows, then bar + composite-grid figures."""
    results_dir = os.path.join(RESULTS_ROOT, d["slug"])
    os.makedirs(results_dir, exist_ok=True)
    row_keys = [m["slug"] for m in d["methods"]]

    metrics_path = os.path.join(results_dir, "baseline_metrics.csv")
    bar_path = os.path.join(results_dir, "baseline_metrics_bar.pdf")
    grid_path = os.path.join(results_dir, "baseline_umaps_confusion.pdf")
    cache_path = os.path.join(results_dir, ".transfer_cache.npz")

    # A rerun may overwrite a method embedding. Always re-score fresh results.
    archived = os.path.basename(RESULTS_ROOT) == "published"
    metrics = load_metrics_csv(metrics_path, row_keys, REQUIRED_METRICS) if archived else None
    transfer_cache = load_confusion_cache(cache_path, row_keys) if archived else {}

    need_metrics = metrics is None
    metrics_rows = {}
    transfer_cache_updated = False
    rows = []
    loaded = {}  # slug -> adata, for subset_to lookups

    # All rows are held for the grid call (plot_AB_projection_multiseed.py
    # convention; a few GB total, immaterial on this server).
    for r, m in enumerate(d["methods"]):
        print(f"\n===== {d['slug']} / {m['name']} ({m['slug']}) =====")
        key = row_keys[r]

        adata = load_method(m, loaded)
        loaded[m["slug"]] = adata

        # If both scalar metrics and the confusion matrix are cached,
        # no label-transfer computation is needed.
        need_transfer = need_metrics or key not in transfer_cache

        if need_transfer:
            res = label_transfer_metrics(
                adata,
                latent_key=m["emb_key"],
                label_key=LABEL_KEY,
                mapping_entity_key=ENTITY_KEY,
                n_neighbors=NNBORS,
                weights=KNN_WEIGHTS,
                n_jobs=-1,
            )

            print(f"{res['n_ref']} ref -> {res['n_query']} query cells")
            if need_metrics:
                metrics_rows[key] = res["metrics"]
            print(res["metrics"])

            transfer_cache[key] = {
                "confusion": res["confusion"],
                "labels": res["labels"],
            }
            transfer_cache_updated = True
        else:
            print("Using cached metrics/confusion; skipping label transfer.")

        ensure_umap(adata, m["emb_key"])

        rows.append(
            {
                "name": m["name"],
                "adata": adata,
                "confusion": transfer_cache[key]["confusion"],
                "labels": transfer_cache[key]["labels"],
            }
        )

    if need_metrics:
        metrics = pd.DataFrame.from_dict(metrics_rows, orient="index")
        metrics.index.name = "method"
        metrics = metrics.loc[row_keys]
        metrics.to_csv(metrics_path)
        print(f"\nSaved {metrics_path}")
    else:
        print(f"\nReused {metrics_path}")

    if transfer_cache_updated:
        save_confusion_cache(cache_path, transfer_cache)

    # AB tissue panel: fixed category order + default_20 for compatibility
    # with the established AB figures (2026-09-14); AD keeps sorted union
    grid_categories = {"tissue": AB_TISSUE_ORDER} if d["slug"] == "AB" else None
    grid_palettes = {"tissue": AB_TISSUE_PALETTE} if d["slug"] == "AB" else None
    plot_umap_confusion_grid(rows, UMAP_COLS, grid_path,
                             categories=grid_categories,
                             palettes=grid_palettes)
    print(f"Saved {grid_path}")

    # csv stays slug-indexed (cache row ids); the bar legend shows names.
    colors = [METHOD_COLORS[m["slug"]] for m in d["methods"]]
    display = metrics.rename(index={m["slug"]: m["name"] for m in d["methods"]})
    plot_grouped_bar(display, bar_path, colors=colors)
    print(f"Saved {bar_path}")

    print(f"\n[{d['slug']}]")
    print(metrics.to_string())


def main():
    import argparse
    global RESULTS_ROOT
    parser = argparse.ArgumentParser(description="Transfer scores and UMAP/confusion panels")
    parser.add_argument("--source", choices=["published", "rerun"], default="published")
    parser.add_argument("--datasets", nargs="+", choices=["AB", "AD"], default=["AB", "AD"])
    args = parser.parse_args()
    RESULTS_ROOT = os.path.join(RESULTS_ROOT, args.source)
    apply_paper_style()
    for d in DATASETS:
        if d["slug"] not in args.datasets:
            continue
        if args.source == "published":
            for method in d["methods"]:
                method["path"] = os.path.join(TASK_DIR, "../../../data/figure3/transfer", d["slug"], method["slug"] + ".h5ad")
        print(f"\n############ dataset {d['slug']} ############")
        run_dataset(d)


if __name__ == "__main__":
    main()
