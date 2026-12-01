#!/usr/bin/env python
"""
01_prepare.py - Build standardized base pairs for both experiments and preview
the perturbation geometry.

Per dataset x experiment, writes results/<ds>/<exp>/base_pair.h5ad +
preprocess_metadata.json + preview figures under figures/. For the partial
experiment also writes the shared-label availability table + figure across
overlay ratios (method-independent; defines the *_shared evaluation sets used by
04_evaluate.py), 2026-11-23.

For heart_merfish partial, slice_1 is translated so the two bounding boxes' min
corners coincide before cropping (the sections ship in translated frames);
alignment-check figures + per-label centroid distances are logged for visual
review.

Usage:
    python 01_prepare.py --dataset sagittal3
    python 01_prepare.py --dataset heart_merfish
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    get_dataset, get_experiment, build_label_colors,
    SLICE_COL, SPATIAL_KEY, REF_SLICE, QUERY_SLICE, BASE_SEED, NORMALIZE_TARGET,
)
from perturbations import split_slice, tps_deformation, align_bboxes, crop_slices


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def setup_plotting():
    plt.rcParams.update({
        "font.family": "Helvetica",
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
    })
    sc._settings.settings._vector_friendly = True


def save_fig(fig, path, also_png=False):
    fig.savefig(path, bbox_inches="tight")
    if also_png:
        fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


def compute_spot_size(adata, spatial_key=SPATIAL_KEY):
    sp_ = adata.obsm[spatial_key]
    x_range = sp_[:, 0].max() - sp_[:, 0].min()
    y_range = sp_[:, 1].max() - sp_[:, 1].min()
    return float(np.sqrt((x_range * y_range) / adata.n_obs))


def plot_spatial(adata, color_col, palette, title, path, spot_size, also_png=False):
    fig, ax = plt.subplots(1, 1, figsize=(4, 4))
    sc.pl.spatial(adata, color=color_col, palette=palette, spot_size=spot_size,
                  title=title, ax=ax, show=False)
    save_fig(fig, path, also_png=also_png)


# ---------------------------------------------------------------------------
# Acquisition: raw data -> (slice_0, slice_1) subsets
# ---------------------------------------------------------------------------

def acquire_split_z(raw, acq, log):
    slabs = split_slice(raw, spatial_key=acq["spatial_key"],
                        split_num=acq["split_num"], axis=acq["axis"])
    for i, s in enumerate(slabs):
        log.info(f"  slab {i}: n={s.n_obs}")
    idx = acq.get("slice_indices", [0, 1])
    return slabs[idx[0]].copy(), slabs[idx[1]].copy()


def acquire_subset(raw, acq, log):
    keep = acq["values"]
    sub = raw[raw.obs[acq["col"]].isin(keep)]
    s0 = sub[sub.obs[acq["col"]] == acq["ref"]].copy()
    s1 = sub[sub.obs[acq["col"]] == acq["query"]].copy()
    log.info(f"  {acq['ref']} (-> {REF_SLICE}): n={s0.n_obs}; "
             f"{acq['query']} (-> {QUERY_SLICE}): n={s1.n_obs}")
    return s0, s1


ACQUIRE = {"split_z": acquire_split_z, "subset": acquire_subset}


# ---------------------------------------------------------------------------
# Shared preprocessing (mirrors the old deformation/01_explore.py)
# ---------------------------------------------------------------------------

def preprocess(pair, normalized, log):
    if normalized:
        x_max = pair.X.max() if hasattr(pair.X, "max") else pair.X.toarray().max()
        log.info(f"Already normalized; X max={x_max:.2f} (expect ~4-5 for log1p)")
        return pair
    log.info(f"Raw counts detected; normalizing (target_sum={NORMALIZE_TARGET})...")
    if "counts" not in pair.layers:
        pair.layers["counts"] = pair.X.copy()
    pair.X = pair.X.copy()
    sc.pp.normalize_total(pair, target_sum=NORMALIZE_TARGET)
    sc.pp.log1p(pair)
    return pair


def ensure_sparse_x(adata, log):
    """TISCOPE calls adata.X.toarray(), so X (and the counts layer) must be sparse."""
    if not sp.issparse(adata.X):
        log.info("  Converting X to CSR (TISCOPE requires sparse X)...")
        adata.X = sp.csr_matrix(adata.X)
    if "counts" in adata.layers and not sp.issparse(adata.layers["counts"]):
        adata.layers["counts"] = sp.csr_matrix(adata.layers["counts"])
    return adata


def build_pair(raw, ds_cfg, exp, log):
    """Acquire two slices, standardize columns, preprocess; returns (pair, meta)."""
    acq = ds_cfg[f"{exp}_acquire"]
    s0, s1 = ACQUIRE[acq["mode"]](raw, acq, log)

    for a, name in [(s0, REF_SLICE), (s1, QUERY_SLICE)]:
        a.obs[SLICE_COL] = pd.Categorical([name] * a.n_obs)
    pair = ad.concat([s0, s1], join="inner")
    pair.obs[SLICE_COL] = pd.Categorical(pair.obs[SLICE_COL].astype(str))
    pair.uns = {}

    label_col = ds_cfg["label_col"]
    pair.obs[label_col] = pair.obs[label_col].astype("category")

    pair = preprocess(pair, ds_cfg["normalized"], log)
    pair = ensure_sparse_x(pair, log)
    # Drop uns for cross-env read compatibility (older anndata in the
    # nichecompass env cannot decode newer scanpy's log1p entry)
    pair.uns = {}
    return pair


# ---------------------------------------------------------------------------
# Partial: bbox alignment (heart) + shared-label availability across ratios
# ---------------------------------------------------------------------------

def align_partial_pair(pair, ds_cfg, out_dir, label_colors, spot_size, log):
    """Translate slice_1 so bbox min corners coincide (heart); write check figs."""
    label_col = ds_cfg["label_col"]

    m0 = (pair.obs[SLICE_COL] == REF_SLICE).to_numpy()
    m1 = (pair.obs[SLICE_COL] == QUERY_SLICE).to_numpy()
    s0, s1 = pair[m0].copy(), pair[m1].copy()

    if ds_cfg.get("partial_align") != "bbox":
        return None

    fig_dir = out_dir / "figures" / "align_check"
    fig_dir.mkdir(parents=True, exist_ok=True)

    offset = align_bboxes(s1, s0, SPATIAL_KEY)
    log.info(f"Bbox alignment: slice_1 translated by ({offset[0]:.1f}, {offset[1]:.1f})")

    # Per-shared-label centroid distances after alignment (absolute units)
    lab = pair.obs[label_col].astype(str).to_numpy()
    c0 = {l: s0.obsm[SPATIAL_KEY][lab[m0] == l].mean(axis=0)
          for l in sorted(set(lab[m0]) & set(lab[m1]))}
    c1 = {l: s1.obsm[SPATIAL_KEY][lab[m1] == l].mean(axis=0) for l in c0}
    d = pd.DataFrame({l: np.linalg.norm(c0[l] - c1[l]) for l in c0}, index=["dist"]).T
    ext = np.mean([(s0.obsm[SPATIAL_KEY].max(0) - s0.obsm[SPATIAL_KEY].min(0)),
                   (s1.obsm[SPATIAL_KEY].max(0) - s1.obsm[SPATIAL_KEY].min(0))], axis=0)
    log.info("Shared-label centroid distances after alignment (um):")
    for l, row in d.iterrows():
        log.info(f"  {l:18s} {row['dist']:8.1f}")
    log.info(f"mean={d['dist'].mean():.1f}, median={d['dist'].median():.1f}, "
             f"max={d['dist'].max():.1f} um "
             f"({100 * d['dist'].mean() / np.sqrt(np.prod(ext)):.2f}% of bbox diagonal)")

    # Apply the same translation to the combined pair
    pair.obsm[SPATIAL_KEY] = pair.obsm[SPATIAL_KEY].copy()
    pair.obsm[SPATIAL_KEY][m1] += offset

    # Check figures: side-by-side label maps + overlay by slice + centroid links.
    # s1 is already aligned in place by align_bboxes; do not add the offset again.
    plot_spatial(s0, label_col, label_colors, REF_SLICE,
                 fig_dir / f"align_{REF_SLICE}.pdf", spot_size, also_png=True)
    plot_spatial(s1, label_col, label_colors, f"{QUERY_SLICE} (aligned)",
                 fig_dir / f"align_{QUERY_SLICE}.pdf", spot_size, also_png=True)
    plot_spatial(pair, SLICE_COL, None, "overlay (by slice)",
                 fig_dir / "align_overlay_by_slice.pdf", spot_size, also_png=True)

    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    ax.scatter(*s0.obsm[SPATIAL_KEY].T, s=1, c="#c8c8c8", rasterized=True)
    ax.scatter(*s1.obsm[SPATIAL_KEY].T, s=1, c="#828282", rasterized=True)
    for l in c0:
        p0, p1 = c0[l], c1[l]
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="k", linewidth=0.8)
        ax.scatter(*p0, s=45, color=label_colors[l], edgecolor="k", linewidth=0.4, zorder=3)
        ax.scatter(*p1, s=45, color=label_colors[l], edgecolor="k", linewidth=0.4,
                   marker="s", zorder=3)
    ax.set_title("Shared-label centroids: circle=slice_0, square=slice_1 (aligned)")
    ax.set_aspect("equal")
    save_fig(fig, fig_dir / "align_centroid_links.pdf", also_png=True)
    return offset


def shared_label_table(pair, ds_cfg, exp_cfg, out_dir, log):
    """Crop-only sweep: for each ratio, label availability defines the *_shared
    evaluation set (method-independent), 2026-11-23."""
    label_col = ds_cfg["label_col"]
    axis = exp_cfg["crop_axis"]
    m0 = (pair.obs[SLICE_COL] == REF_SLICE).to_numpy()
    m1 = (pair.obs[SLICE_COL] == QUERY_SLICE).to_numpy()
    s0, s1 = pair[m0].copy(), pair[m1].copy()

    rows = []
    for r in exp_cfg["overlay_ratios"]:
        a0, a1 = (s0, s1) if r == 1.0 else crop_slices(s0, s1, SPATIAL_KEY, r, axis=axis)
        l0 = a0.obs[label_col].astype(str).to_numpy()
        l1 = a1.obs[label_col].astype(str).to_numpy()
        ref_cats = set(np.unique(l0))
        shared = sorted(ref_cats & set(np.unique(l1)))
        mask = np.isin(l1, shared)
        rows.append(dict(
            overlay_ratio=r,
            n_query=int(a1.n_obs),
            n_shared_cells=int(mask.sum()),
            n_query_only_cells=int((~mask).sum()),
            label_coverage=float(mask.mean()),
            K_shared=len(shared),
            K_total=int(pair.obs[label_col].nunique()),
            query_only_labels=";".join(sorted(set(np.unique(l1)) - ref_cats)),
            ref_only_labels=";".join(sorted(ref_cats - set(np.unique(l1)))),
        ))
        log.info(f"  ratio={r}: n_query={a1.n_obs}, K_shared={len(shared)}, "
                 f"n_shared_cells={int(mask.sum())}")
    df = pd.DataFrame(rows)
    metrics_dir = out_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    csv_path = metrics_dir / "shared_labels_vs_ratio.csv"
    df.to_csv(csv_path, index=False)

    # Figure: cell-level label coverage (shared-label cells / all query cells)
    # vs ratio; single panel (2026-11-24). Sorted by ratio for a monotone line.
    d = df.sort_values("overlay_ratio")
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot(d["overlay_ratio"], d["label_coverage"], "-o", color="#1f77b4",
            markersize=5, linewidth=1.6)
    ax.set_xlabel("Overlap Ratio")
    ax.set_ylabel("Cell-level label coverage")
    ax.set_ylim(0, 1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save_fig(fig, out_dir / "figures" / "label_coverage_vs_ratio.pdf", also_png=True)
    log.info(f"Shared-label table -> {csv_path}")
    return df


# ---------------------------------------------------------------------------
# Previews per experiment
# ---------------------------------------------------------------------------

def deformation_previews(pair, ds_cfg, exp_cfg, out_dir, label_colors, spot_size, log):
    label_col = ds_cfg["label_col"]
    preview_dir = out_dir / "figures" / "deform_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    s1 = pair[pair.obs[SLICE_COL] == QUERY_SLICE].copy()
    for ns in exp_cfg["preview_noise_scales"]:
        a = s1.copy()
        np.random.seed(BASE_SEED + int(ns * 1000))
        tps_deformation(a, SPATIAL_KEY, SPATIAL_KEY,
                        grid_num=exp_cfg["grid_num"], tps_noise_scale=ns,
                        alpha=exp_cfg["tps_alpha"])
        plot_spatial(a, label_col, label_colors,
                     f"{QUERY_SLICE} deformed (noise_scale={ns})",
                     preview_dir / f"spatial_deformed_{ns}.pdf", spot_size)
        log.info(f"  preview noise_scale={ns}")


def partial_previews(pair, ds_cfg, exp_cfg, out_dir, spot_size, log):
    preview_dir = out_dir / "figures" / "partial_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    m0 = (pair.obs[SLICE_COL] == REF_SLICE).to_numpy()
    m1 = (pair.obs[SLICE_COL] == QUERY_SLICE).to_numpy()
    s0, s1 = pair[m0].copy(), pair[m1].copy()
    for r in exp_cfg["preview_ratios"]:
        a0, a1 = (s0, s1) if r == 1.0 else crop_slices(s0, s1, SPATIAL_KEY, r, axis=exp_cfg["crop_axis"])
        p = ad.concat([a0, a1], join="inner")
        p.obs[SLICE_COL] = pd.Categorical(p.obs[SLICE_COL].astype(str))
        title = "overlay_ratio=1.0 (baseline)" if r == 1.0 else f"overlay_ratio={r} (crop)"
        plot_spatial(p, SLICE_COL, None, title, preview_dir / f"overlay_{r}.pdf", spot_size)
        log.info(f"  preview ratio={r}: n={p.n_obs} (s0={a0.n_obs}, s1={a1.n_obs})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def prepare_experiment(raw, ds_cfg, exp, log):
    exp_cfg = get_experiment(exp)
    out_dir = ds_cfg["results_dir"] / exp
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"=== {ds_cfg['name']} | {exp} ===")
    pair = build_pair(raw, ds_cfg, exp, log)
    label_col = ds_cfg["label_col"]

    label_colors = build_label_colors(pair.obs[label_col].cat.categories)
    spot_sizes = {s: compute_spot_size(pair[pair.obs[SLICE_COL] == s])
                  for s in pair.obs[SLICE_COL].cat.categories}
    spot_size = float(np.mean(list(spot_sizes.values())))
    log.info(f"Pair: {pair.shape}, spot_size={spot_size:.1f}, "
             f"labels={pair.obs[label_col].nunique()}")

    # Base spatial plots (color by label, unified palette)
    for s in pair.obs[SLICE_COL].cat.categories:
        plot_spatial(pair[pair.obs[SLICE_COL] == s].copy(), label_col, label_colors, s,
                     fig_dir / f"spatial_{s}.pdf", spot_size)

    align_offset = None
    if exp == "partial":
        align_offset = align_partial_pair(pair, ds_cfg, out_dir, label_colors, spot_size, log)

    if exp == "deformation":
        deformation_previews(pair, ds_cfg, exp_cfg, out_dir, label_colors, spot_size, log)
    else:
        shared_label_table(pair, ds_cfg, exp_cfg, out_dir, log)
        partial_previews(pair, ds_cfg, exp_cfg, out_dir, spot_size, log)

    base_path = out_dir / "base_pair.h5ad"
    pair.write_h5ad(base_path)
    log.info(f"Base pair -> {base_path}")

    meta = {
        "dataset": ds_cfg["name"], "experiment": exp,
        "label_col": label_col, "slice_col": SLICE_COL, "spatial_key": SPATIAL_KEY,
        "ref_slice": REF_SLICE, "query_slice": QUERY_SLICE,
        "species": ds_cfg["species"], "map_genes_to_mouse": ds_cfg["map_genes_to_mouse"],
        "spot_size": spot_size, "spot_sizes": spot_sizes,
        "n_cells": int(pair.n_obs), "n_genes": int(pair.n_vars),
        "n_labels": int(pair.obs[label_col].nunique()),
        "label_categories": list(pair.obs[label_col].cat.categories.astype(str)),
        "acquire": ds_cfg[f"{exp}_acquire"],
    }
    if exp == "deformation":
        meta.update(noise_scales=exp_cfg["noise_scales"],
                    nc_noise_scales=exp_cfg["nc_noise_scales"],
                    grid_num=exp_cfg["grid_num"], tps_alpha=exp_cfg["tps_alpha"],
                    base_seed=BASE_SEED)
    else:
        meta.update(overlay_ratios=exp_cfg["overlay_ratios"],
                    nc_overlay_ratios=exp_cfg["nc_overlay_ratios"],
                    crop_axis=exp_cfg["crop_axis"], base_seed=BASE_SEED,
                    align=ds_cfg.get("partial_align"),
                    align_offset=None if align_offset is None else [float(x) for x in align_offset])
    meta_path = out_dir / "preprocess_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    log.info(f"Metadata -> {meta_path}")


def main():
    setup_plotting()
    parser = argparse.ArgumentParser(description="Prepare base pairs for both experiments")
    parser.add_argument("--dataset", required=True, choices=["sagittal3", "heart_merfish"])
    args = parser.parse_args()
    ds_cfg = get_dataset(args.dataset)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log = logging.getLogger(__name__)
    log.info(f"Loading {ds_cfg['data_path']}")
    raw = ad.read_h5ad(ds_cfg["data_path"])
    log.info(f"Raw: {raw.shape}")

    for exp in ["deformation", "partial"]:
        prepare_experiment(raw, ds_cfg, exp, log)
    log.info("Done.")


if __name__ == "__main__":
    main()
