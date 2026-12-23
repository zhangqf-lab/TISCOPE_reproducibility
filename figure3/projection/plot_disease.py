"""Merged (all-method) projection figures for heart injury + colitis, separately.

Merged counterpart of plot_baselines_projection.py (2026-09-06): TISCOPE and
NicheCompass join SCALEX / scArches — their adatas and OPS csvs are read
read-only from the conventional experiments (heart = the raw-counts variant
experiments/heart_injury_rawcounts, whose NicheCompass inputs are the SVG-feature
rerun since 2026-09-10; colitis = tasks/projection_comparison;
the figures there stay untouched). Per dataset: (1) OPS grouped bar — one bar
per method (tiscope #8fc31f, nichecompass #2ea7e0, baselines grays; heart =
single group labeled "colitis", 2026-09-06), values annotated, from each
dataset's two ops_scores.csv (published + baselines). (2) One UMAP grid, 4
rows x 4 cols (rows: tiscope, nichecompass, scalex, scarches; cols: batch /
tissue label / ref-query / disease-specific binary, titled injury-related /
colitis-related) — heart batch relabeled Batch 1/2 and tissue structure overlaid with
Injured (plot_rawcounts_comparison.py); colitis plain Leiden_neigh +
DISEASE_MODULES binary (plot_projection_comparison.py). Column categories
are unified across methods and stored uns colors dropped
(common_projection_evaluation.align_grid_categories, 2026-09-13) so colors
match the shared per-column legend in every row. UMAPs reuse the stored X_umap (computed
deterministically from the latent if absent, the 04_evaluate.py convention).
Outputs to projection_metrics/{heart_injury,colitis}/: ops_comparison_merged.pdf,
umaps_merged.pdf. tiscope env, CPU only. The TISCOPE+NicheCompass-only variant
plot_tn_projection.py reuses these functions with a 2-method subset (2026-11-30).
"""

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402

sc._settings.settings._vector_friendly = True

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_ROOT = os.path.join(TASK_DIR, "projection_metrics")

DISEASE_MODULES = ["SM2", "ME3", "ME4", "MES2", "MU5", "MU6", "MU7", "MU8", "LUM"]

sys.path.insert(0, os.path.dirname(TASK_DIR))
from common_projection_evaluation import align_grid_categories  # noqa: E402

DATA = os.path.join(TASK_DIR, "../../../data/figure3/clinical")

def inputs(dataset):
    return {m: (os.path.join(DATA, dataset, m + ".h5ad"),
                "nichecompass_latent" if m == "nichecompass" else "latent",
                "mapping_entity" if m == "nichecompass" else "projection")
            for m in METHODS}

def ops(dataset):
    return [os.path.join(DATA, dataset, "ops_" + m + ".csv") for m in ("spatial", "baselines")]

# heart tissue structure / injury highlight (plot_rawcounts_comparison.py)
LABEL_PALETTE = ["blue", "orange", "red"]
DISEASE_COLOR = "#d62728"  # colitis disease-module red (plot_projection_comparison.py)
OTHER_COLOR = "#c8c8c8"

# per-method bar colors: AB/AD projection_metrics palette (TISCOPE green,
# NicheCompass blue, non-spatial baselines grays; figure color convention)
METHOD_COLORS = {
    "tiscope": "#8fc31f",
    "nichecompass": "#2ea7e0",
    "scalex": "#8f8f8f",
    "scarches": "#4f4f4f",
}
METHODS = ("tiscope", "nichecompass", "scalex", "scarches")
# display names for legends / panel titles (csv slugs stay lowercase)
METHOD_NAMES = {"tiscope": "TISCOPE", "nichecompass": "NicheCompass",
                "scalex": "SCALEX", "scarches": "scArches"}

# heart output batch values are reference/query; relabel to slice names
BATCH_RELABEL = {"query": "Batch 1", "reference": "Batch 2"}
BATCH_KEY = "batch"

DATASETS = {
    "heart_injury": {
        # (h5ad path, latent obsm key, ref/query obs col) — calc_ops_heart.py
        # for the published methods, run_{scalex,scarches}_heart_injury.py here
        "inputs": inputs("heart_injury"),
        "ops_csvs": ops("heart_injury"),
        "ops_groups": [("heart injury", None)],  # (label, colitis scope or None)
        "label_col": "structure",
        # OPS label is structure + "Injured" (calc_ops_heart.py 3-class), so
        # the tissue panel overlays injured cells on the label
        "label_overlay_disease": True,
        "disease": ("condition", ("injure",)),
        "disease_name": "Injured",
        "disease_title": "injury-related",
        "relabel_batch": True,
    },
    "colitis": {
        "inputs": inputs("colitis"),
        "ops_csvs": ops("colitis"),
        "ops_groups": [("colitis", "all_cells")],
        "label_col": "Leiden_neigh",
        "disease": ("Leiden_neigh", tuple(DISEASE_MODULES)),
        "disease_name": "disease module",
        "disease_title": "colitis-related",
        "relabel_batch": False,
    },
}

plt.rcParams["font.family"] = "Helvetica"
plt.rcParams["pdf.fonttype"] = 42


def plot_ops_bar(cfg, out_path, methods=METHODS):
    """One bar per method; heart = single group, colitis = one group per scope.
    Heart csvs are (method, OPS); colitis csvs are long-format with a scope
    column — indexed (method, scope) so each group xs()es its scope.
    methods subsettable for the TN-only variant (plot_tn_projection.py,
    2026-11-30)."""
    if cfg["ops_groups"][0][1] is None:  # heart: no scopes
        ops = pd.concat(
            [pd.read_csv(p).set_index("method")["OPS"] for p in cfg["ops_csvs"]]
        )
        groups = [(label, ops) for label, _ in cfg["ops_groups"]]
    else:  # colitis: one group per scope
        long = pd.concat(
            [pd.read_csv(p) for p in cfg["ops_csvs"]]
        ).set_index(["method", "scope"])["OPS"]
        groups = [(label, long.xs(scope, level="scope"))
                  for label, scope in cfg["ops_groups"]]

    x = np.arange(len(groups))
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(1.8 + 2.6 * len(groups), 3.4))
    for i, method in enumerate(methods):
        vals = [ops[method] for _, ops in groups]
        pos = x + (i - (len(methods) - 1) / 2) * width
        bars = ax.bar(pos, vals, width, label=METHOD_NAMES[method],
                      color=METHOD_COLORS[method])
        for b, val in zip(bars, vals):
            ax.annotate(f"{val:.2f}", (b.get_x() + b.get_width() / 2, val),
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [name for name, _ in groups])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("OPS")
    ax.legend(frameon=False)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def disease_binary(adata, disease_cfg, disease_name):
    """Binary disease-specific category; disease last so it draws on top of
    the gray 'other' cells."""
    col, values = disease_cfg
    is_disease = adata.obs[col].astype(str).isin(values)
    return pd.Categorical(
        np.where(is_disease, disease_name, "other"),
        categories=["other", disease_name],
    )


def label_with_disease(adata, label_col, disease_cfg, disease_name):
    """Label col with diseased cells overridden by disease_name (last
    category, drawn on top) — the calc_ops_heart.py OPS 3-class label.
    Category order is the label col's (already unified across methods) +
    disease last, so every row colors categories identically."""
    labels = adata.obs[label_col].astype(str).copy()
    col, values = disease_cfg
    labels[adata.obs[col].astype(str).isin(values)] = disease_name
    label_cats = list(adata.obs[label_col].cat.categories) + [disease_name]
    return pd.Categorical(labels, categories=label_cats)


def plot_umap_grid(name, cfg, out_path, methods=METHODS):
    """Methods x (batch / label / ref-query / disease-specific), shared
    legends below. methods subsettable for the TN-only variant
    (plot_tn_projection.py, 2026-11-30)."""
    # Load all methods first: color columns are unified across rows before
    # plotting. (batch / label share the col name; ref-query differs per
    # method — projection vs mapping_entity — so unify by value union.)
    loaded = []
    for method in methods:
        path, latent_key, entity_col = cfg["inputs"][method]
        adata = sc.read_h5ad(path)
        print(f"{name} / {method}: {adata.shape}")
        if "X_umap" not in adata.obsm:
            sc.pp.neighbors(adata, use_rep=latent_key, key_added="eval",
                            random_state=0)
            sc.tl.umap(adata, neighbors_key="eval", random_state=0)
        if cfg["relabel_batch"]:
            # batch panel shows slice names: Batch 1 = query/injured,
            # Batch 2 = reference/normal
            adata.obs[BATCH_KEY] = (
                adata.obs[BATCH_KEY].astype(str).map(BATCH_RELABEL)
            )
        loaded.append((method, adata, entity_col))

    align_grid_categories(
        [(adata, BATCH_KEY) for _, adata, _ in loaded]
        + [(adata, cfg["label_col"]) for _, adata, _ in loaded]
        + [(adata, entity_col) for _, adata, entity_col in loaded]
    )
    # _disease and the overlay label set their own explicit categories, so
    # they are consistent by construction.

    fig, axes = plt.subplots(
        len(methods), 4, figsize=(16, 4 * len(methods)), squeeze=False
    )
    legends = [None] * 4

    for r, (method, adata, entity_col) in enumerate(loaded):
        adata.obs["_disease"] = disease_binary(
            adata, cfg["disease"], cfg["disease_name"]
        )

        label_key, label_title, label_palette = cfg["label_col"], None, None
        if cfg.get("label_overlay_disease"):
            labels = label_with_disease(
                adata, cfg["label_col"], cfg["disease"], cfg["disease_name"]
            )
            adata.obs["_label_disease"] = labels
            label_key = "_label_disease"
            label_title = "tissue structure"
            label_palette = LABEL_PALETTE

        plots = [
            (BATCH_KEY, "batch", None),
            (label_key, label_title or label_key, label_palette),
            (entity_col, "ref / query", None),
            ("_disease", cfg["disease_title"], [OTHER_COLOR, DISEASE_COLOR]),
        ]

        for c, (color, title, palette) in enumerate(plots):
            ax = axes[r, c]
            sc.pl.umap(
                adata, color=color, palette=palette, ax=ax,
                show=False, title=f"{METHOD_NAMES[method]} - {title}"
            )
            ax.set_box_aspect(1)

            leg = ax.get_legend()
            if leg:
                if legends[c] is None:
                    legends[c] = (
                        leg.legend_handles,
                        [t.get_text() for t in leg.get_texts()],
                    )
                leg.remove()

    # Lay out UMAPs before adding legends.
    fig.tight_layout()

    # Figure-level legends extend downward instead of shrinking the UMAPs.
    for c, legend in enumerate(legends):
        if legend is None:
            continue

        handles, labels = legend
        max_len = max(map(len, labels))
        ncol = min(len(labels), max(1, 16 // max_len))

        pos = axes[0, c].get_position()
        fig.legend(
            handles, labels,
            loc="upper center",
            bbox_to_anchor=((pos.x0 + pos.x1) / 2, 0),
            ncol=ncol,
            frameon=False,
        )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    for name, cfg in DATASETS.items():
        out_dir = os.path.join(RESULTS_ROOT, name)
        os.makedirs(out_dir, exist_ok=True)

        ops_path = os.path.join(out_dir, "ops_comparison_merged.pdf")
        plot_ops_bar(cfg, ops_path)
        print(f"Saved {ops_path}")

        umap_path = os.path.join(out_dir, "umaps_merged.pdf")
        plot_umap_grid(name, cfg, umap_path)
        print(f"Saved {umap_path}")


if __name__ == "__main__":
    main()
