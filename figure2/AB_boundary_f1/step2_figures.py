"""Step 2: figures for the AB boundary F1 task (notebook-composite style).

Outputs in figures/:
- umap_AB_TISCOPE.pdf, umap_AB_no_recon.pdf : 3-row UMAP panels (tissue / batch / cluster; ablation titled TISCOPE_nf)
- spatial_AB_boundary.pdf                   : one row per example slice, TISCOPE vs TISCOPE_nf vs GT tissue
- boundary_f1_summary.pdf                   : micro P/R/F1 bars, per-slice F1, k-sensitivity
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import wilcoxon
from statannotations.Annotator import Annotator

from step1_metrics import (
    K_HEADLINE,
    K_SWEEP,
    NORECON_CLUSTER_KEY,
    NORECON_H5AD,
    NORECON_LOUVAIN_RES,
    NORECON_NEIGHBORS_KEY,
    RESULTS,
    SLICE_KEY,
    TISCOPE_H5AD,
    TISSUE_KEY,
)

HERE = Path(__file__).parent
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)

SPATIAL_SLICES = ["MsBrainAgingSpatialDonor_11-slice_0", "MsBrainAgingSpatialDonor_12-slice_0"]  # second example added (2026-10-17)
SPOT_SIZE = 40  # 30 -> 40: less scattered look (2026-08-24)
TISCOPE_COLOR = "#2a78d6"
ABLATION_GRAYS = ["#a3a3a3", "#6e6e6e", "#4d4d4d"]  # one per ablation method, in order
NORECON_LABEL = "TISCOPE_nf"  # display name for the no-recon ablation, matches rebuttal-wide naming (2026-10-22)
METHOD_COLOR = {"TISCOPE": TISCOPE_COLOR, NORECON_LABEL: ABLATION_GRAYS[0]}

plt.rcParams["font.family"] = "Helvetica"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["axes.unicode_minus"] = False
sc.settings.figdir = FIGURES
sc.settings._vector_friendly = True
sc.set_figure_params(dpi=120, dpi_save=300, facecolor="w", frameon=True, figsize=(4, 4.5))


def label_axes(axes):
    for ax in np.atleast_1d(axes):
        ax.set_xlabel("UMAP1", fontsize=15)
        ax.set_ylabel("UMAP2", fontsize=15)


def umap_panel(adata, cluster_key, cluster_title, outfile):
    ax = sc.pl.embedding(
        adata, basis="X_umap", color=[TISSUE_KEY, SLICE_KEY, cluster_key],
        title=[TISSUE_KEY, SLICE_KEY, cluster_title], ncols=1,
        legend_fontsize=10, show=False,
    )
    label_axes(ax)
    plt.savefig(FIGURES / outfile, bbox_inches="tight")
    plt.close()


def spatial_panel(adata):
    palette = dict(zip(adata.obs["louvain"].cat.categories, adata.uns["louvain_colors"]))
    panels = [("louvain", "TISCOPE", palette), (NORECON_CLUSTER_KEY, NORECON_LABEL, palette), (TISSUE_KEY, "Ground truth", None)]
    fig, axes = plt.subplots(len(SPATIAL_SLICES), 3, figsize=(12, 4.5 * len(SPATIAL_SLICES)))
    for row, (slice_id, ax_row) in enumerate(zip(SPATIAL_SLICES, np.atleast_2d(axes))):
        sub = adata[adata.obs[SLICE_KEY] == slice_id]
        short = slice_id.replace("MsBrainAgingSpatialDonor_", "Donor ").replace("-slice_", " slice ")
        for ax, (key, title, pal) in zip(ax_row, panels):
            # method title on the top row only; slice label once per row, on the left (2026-10-22)
            sc.pl.spatial(sub, color=key, palette=pal, title=title if row == 0 else "", ax=ax,
                          frameon=False, spot_size=SPOT_SIZE, legend_fontsize=10, show=False)
        ax_row[0].text(-0.06, 0.5, short, transform=ax_row[0].transAxes,
                       rotation=90, va="center", ha="center", fontsize=15)
        # equal-aspect panels sit centered in taller slots; anchor rows toward each other (2026-10-22)
        n_rows = len(SPATIAL_SLICES)
        for ax in ax_row:
            ax.set_anchor("S" if row == 0 else ("N" if row == n_rows - 1 else "C"))
    fig.subplots_adjust(wspace=0.2, hspace=0)  # rows adjacent; anchoring removes slot slack (2026-10-22)
    fig.savefig(FIGURES / "spatial_AB_boundary.pdf", bbox_inches="tight")
    plt.close(fig)


def summary_panel():
    summary = pd.read_csv(RESULTS / "boundary_f1_summary.csv")
    per_slice = pd.read_csv(RESULTS / "boundary_f1_per_slice.csv")
    # step1 CSVs keep the internal id no_recon; show TISCOPE_nf in all figure labels (2026-10-22)
    summary["method"] = summary["method"].replace({"no_recon": NORECON_LABEL})
    per_slice["method"] = per_slice["method"].replace({"no_recon": NORECON_LABEL})
    methods = ["TISCOPE", NORECON_LABEL]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax in axes:
        ax.grid(False)  # no gridlines in summary panels (2026-08-24)

    # (a) micro precision / recall / F1 at headline k
    head = summary[summary.k == K_HEADLINE].set_index("method").loc[methods]
    metrics = ["Boundary_Precision", "Boundary_Recall", "Boundary_F1"]
    x = np.arange(len(metrics))
    w = 0.35
    for i, m in enumerate(methods):
        axes[0].bar(x + (i - 0.5) * w, head.loc[m, metrics], w, label=m, color=METHOD_COLOR[m])
    axes[0].set_xticks(x, ["Precision", "Recall", "F1"])
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel(f"Boundary score (k={K_HEADLINE})")
    axes[0].legend(frameon=False)
    axes[0].spines[["top", "right"]].set_visible(False)

    # (b) per-slice F1 distribution at headline k
    hs = per_slice[per_slice.k == K_HEADLINE]
    for i, m in enumerate(methods):
        vals = hs[hs.method == m]["Boundary_F1"]
        axes[1].scatter(np.full(len(vals), i) + np.random.default_rng(0).uniform(-0.08, 0.08, len(vals)),
                        vals, s=12, alpha=0.7, color=METHOD_COLOR[m], zorder=2)
        axes[1].boxplot(vals, positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                        boxprops=dict(facecolor="none", color=METHOD_COLOR[m]),
                        medianprops=dict(color=METHOD_COLOR[m]),
                        whiskerprops=dict(color=METHOD_COLOR[m]),
                        capprops=dict(color=METHOD_COLOR[m]))
    axes[1].set_xticks(range(len(methods)), methods)
    axes[1].set_ylabel(f"Per-slice boundary F1 (k={K_HEADLINE})")
    axes[1].spines[["top", "right"]].set_visible(False)

    # two-sided Wilcoxon signed-rank on paired per-slice F1 (same slices in both
    # methods); exact values logged to results/boundary_f1_pvalue.csv (2026-10-22)
    wide = hs.pivot(index="slice", columns="method", values="Boundary_F1").dropna()
    w_stat, p_val = wilcoxon(wide["TISCOPE"], wide[NORECON_LABEL])
    pd.DataFrame([{"test": "wilcoxon_signed_rank_two_sided", "a": "TISCOPE", "b": NORECON_LABEL,
                   "n_slices": len(wide), "W": w_stat, "p": p_val}]
                 ).to_csv(RESULTS / "boundary_f1_pvalue.csv", index=False)
    ymin, ymax = axes[1].get_ylim()
    axes[1].set_ylim(ymin, ymax + 0.15 * (ymax - ymin))  # headroom for the bracket
    annot = Annotator(axes[1], [("TISCOPE", NORECON_LABEL)], data=hs, x="method",
                      y="Boundary_F1", order=methods, plot="boxplot")
    annot.configure(test=None, loc="inside", verbose=0)
    # custom text: statannotations' own ns/star formatting mislabels precomputed p (2026-10-22)
    annot.set_custom_annotations([f"p = {p_val:.3f}"])
    annot.annotate()
    axes[1].set_title(f"Wilcoxon signed-rank, n={len(wide)} slices", fontsize=10)

    # (c) F1 vs k
    for m in methods:
        sub = summary[summary.method == m].sort_values("k")
        axes[2].plot(sub.k, sub.Boundary_F1, "o-", color=METHOD_COLOR[m], label=m)
    axes[2].set_xticks(K_SWEEP)
    axes[2].set_xlabel("n_neighbors (k)")
    axes[2].set_ylabel("Boundary F1 (micro)")
    axes[2].legend(frameon=False)
    axes[2].spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIGURES / "boundary_f1_summary.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    adata_t = sc.read(TISCOPE_H5AD)

    # no_recon: own embedding + labels persisted by step1
    adata_n = sc.read(NORECON_H5AD)
    labels = pd.read_csv(RESULTS / "norecon_cluster_labels.csv", index_col=0)
    assert list(labels.index) == list(adata_n.obs_names), "no_recon label order mismatch"
    adata_n.obs[NORECON_CLUSTER_KEY] = labels[NORECON_CLUSTER_KEY].astype("category")

    umap_panel(adata_t, "louvain", "TISCOPE cluster", "umap_AB_TISCOPE.pdf")
    umap_panel(adata_n, NORECON_CLUSTER_KEY, f"{NORECON_LABEL} cluster", "umap_AB_no_recon.pdf")

    # align no_recon labels onto the TISCOPE adata for the shared spatial panel
    assert set(adata_n.obs_names) == set(adata_t.obs_names), "cell sets differ"
    adata_t.obs[NORECON_CLUSTER_KEY] = (
        adata_n.obs[NORECON_CLUSTER_KEY].astype(str).reindex(adata_t.obs_names).astype("category")
    )
    shared_cats = set(adata_t.obs["louvain"].cat.categories) & set(adata_t.obs[NORECON_CLUSTER_KEY].cat.categories)
    assert shared_cats, "no shared cluster categories for a common palette"
    spatial_panel(adata_t)

    summary_panel()
    print(f"figures written to {FIGURES}")


if __name__ == "__main__":
    main()
