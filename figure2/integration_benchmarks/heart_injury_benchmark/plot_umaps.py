"""Merged UMAP grid of the integration benchmark outputs.

Layout follows tasks/ablation_study_legacy/merge_plots.ipynb (2026-09-03): methods as
columns, colorings as rows (structure_condition, batch), method name as the
top-row title only, row key as ylabel on the first column, legend only on the
last column, tight wspace/hspace, savefig tight at dpi 144. Ventricular_injure
is red per the rebuttal request. Helvetica / fonttype 42 / vector-friendly per
visualization.md. TISCOPE (ours) sits last so the legend column is TISCOPE.
In the tissue row/panels, injured spots are enlarged (4x area) and ordered
last in the AnnData so they draw on top; the batch row/panels keep the
original cell order and uniform spot size. UMAP1/UMAP2 axis labels appear on
the bottom-left grid panel only, with the first-column row keys offset above
them; the combined structure+condition label is named "tissue" (2026-09-03).
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
from anndata import AnnData
from scanpy.plotting import palettes as sc_palettes

TASK_DIR = os.path.dirname(os.path.abspath(__file__))

# method display name -> (h5ad, emb key); TISCOPE last so legends sit on it
METHODS = [
    ("TISCOPE", "/data1/liyuzhe/SPACEX_results/model/Liulab_heart_v3/adata.h5ad", "latent"),
    # NicheCompass swapped to the retrained v32 model (2026-09-09)
    ("NicheCompass", "/data1/liyuzhe/SPACEX_results/benchmark/nichecompass/Liulab_heart_v32/sample_integration/09092026_204219/model/adata.h5ad", "nichecompass_latent"),
    ("CAST", "/data1/liyuzhe/SPACEX_results/benchmark/adata_CAST_Liulab_heart_emb_v3.h5ad", "CAST_embedding"),
    ("CellCharter", os.path.join(TASK_DIR, "results/CellCharter/adata.h5ad"), "CellCharter_latent"),
    ("STAligner", os.path.join(TASK_DIR, "results/STAligner/adata.h5ad"), "STAligner_latent"),
    ("BANKSY", os.path.join(TASK_DIR, "results/BANKSY/adata.h5ad"), "BANKSY_latent_harmony"),
    ("SPACE", "/data1/liyuzhe/SPACEX_results/model/Liulab_heart_SPACE_v3/adata.h5ad", "latent"),
]
BATCH_CATS = ["Batch 1", "Batch 2"]
LABEL_CATS = ["Atrial_normal", "Ventricular_normal", "Ventricular_injure"]
# injured region in red (2026-09-03); normals keep default_20 colors
LABEL_PALETTE = ["blue", "orange", "red"]
BATCH_PALETTE = sc_palettes.default_20[: len(BATCH_CATS)]
INJURED_LABEL = "Ventricular_injure"
INJURED_SIZE_MULT = 1  # injured spots 4x base area = 2x diameter
PANEL = 4  # inches per panel (visualization.md (1))

# colleague's methods, wrapped by adapt_new_methods.py (2026-09-03); plotted
# as a separate grid (--new), the 7-method grid above stays unchanged.
# Display order per user (2026-09-05): pca, scarches, scalex, scgpt (zs/ft),
# nicheformer (zs/ft); variants without an adata yet are skipped in run_grid
NEW_METHODS = [
    (name, os.path.join(TASK_DIR, "results/new_methods", d, "adata.h5ad"))
    for name, d in [
        ("PCA", "pca"),
        ("scArches", "scarches"),
        ("SCALEX", "scalex"),
        ("scGPT (zs)", "scgpt_zeroshot"),
        ("scGPT (ft)", "scgpt_finetune"),
        ("Nicheformer (zs)", "nicheformer_zeroshot"),
        ("Nicheformer (ft)", "nicheformer_finetune"),
    ]
]


def setup_style():
    sc.set_figure_params(dpi=80, figsize=(PANEL, PANEL), dpi_save=300)
    sc._settings.settings._vector_friendly = True
    plt.rcParams.update({"font.family": "Helvetica", "pdf.fonttype": 42})


def add_colorings(adata):
    """Cast batch / structure_condition to ordered categoricals in place."""
    adata.obs["batch"] = adata.obs["batch"].astype("category").cat.set_categories(BATCH_CATS)
    adata.obs["tissue"] = (
        adata.obs["structure"].astype(str) + "_" + adata.obs["condition"].astype(str)
    ).astype("category").cat.set_categories(LABEL_CATS)


def load_light(h5ad):
    """Read h5ad into a lightweight AnnData (obs + X_umap), original order."""
    ad = sc.read_h5ad(h5ad, backed="r")
    add_colorings(ad)
    out = AnnData(obs=ad.obs.copy(), obsm={"X_umap": np.asarray(ad.obsm["X_umap"])})
    ad.file.close()
    return out


def order_injured_last(adata):
    """Copy with Ventricular_injure cells moved to the end (drawn on top)."""
    injured = (adata.obs["tissue"] == INJURED_LABEL).values
    order = np.argsort(injured, kind="stable")
    return AnnData(
        obs=adata.obs.iloc[order].copy(),
        obsm={"X_umap": adata.obsm["X_umap"][order]},
    )


def spot_sizes(adata):
    """Per-cell spot sizes: scanpy's auto base, 4x area for injured cells."""
    base = 120_000 / adata.n_obs  # scanpy's default for size=None
    return np.where(
        adata.obs["tissue"] == INJURED_LABEL,
        base * INJURED_SIZE_MULT,
        base,
    )


def run_grid(methods, out_pdf, figdir):
    """Merged grid + individual panels for a list of (name, h5ad) methods."""
    # unfinished variants have no adata.h5ad yet — skip them (joins on rerun)
    missing = [name for name, h5ad in methods if not os.path.exists(h5ad)]
    if missing:
        print(f"[skip] no adata yet: {', '.join(missing)}")
    methods = [(n, h5ad) for n, h5ad in methods if os.path.exists(h5ad)]

    setup_style()
    os.makedirs(os.path.join(figdir, "umaps"), exist_ok=True)

    colorings = [
        ("tissue", LABEL_PALETTE),
        ("batch", BATCH_PALETTE),
    ]
    n_rows, n_cols = len(colorings), len(methods)
    fig, axes = plt.subplots(
        nrows=n_rows, ncols=n_cols,
        figsize=(PANEL * n_cols, PANEL * n_rows), dpi=80,
    )
    fig.subplots_adjust(wspace=0.1, hspace=0.1)
    last = n_cols - 1
    for i, (name, h5ad) in enumerate(methods):
        adata = load_light(h5ad)  # original order, uniform size (batch row)
        adata_inj = order_injured_last(adata)  # tissue row only
        sizes = spot_sizes(adata_inj)
        for j, (key, palette) in enumerate(colorings):
            ax = axes[j, i] if n_rows > 1 else axes[i]
            if key == "tissue":
                sc.pl.umap(
                    adata_inj,
                    color=key,
                    palette=palette,
                    ax=ax,
                    show=False,
                    title=name if j == 0 else "",
                    legend_loc="right margin" if i == last else None,
                    size=sizes,
                )
            else:
                sc.pl.umap(
                    adata,
                    color=key,
                    palette=palette,
                    ax=ax,
                    show=False,
                    title=name if j == 0 else "",
                    legend_loc="right margin" if i == last else None,
                )
            # UMAP1/UMAP2 axis labels on the bottom-left panel only
            if j == n_rows - 1 and i == 0:
                ax.set_xlabel("UMAP1")
                ax.set_ylabel("UMAP2")
            else:
                ax.set_xlabel("")
                ax.set_ylabel("")
            # row keys on the first column, offset above UMAP2 (no overlap)
            if i == 0:
                ax.text(
                    -0.14, 0.85, key, transform=ax.transAxes,
                    rotation=90, ha="center", va="top",
                )

    fig.savefig(os.path.join(figdir, out_pdf), bbox_inches="tight", dpi=144)

    # individual 4x4 panels, visualization.md (1)
    for name, h5ad in methods:
        adata = load_light(h5ad)  # original order, uniform size (batch panel)
        adata_inj = order_injured_last(adata)  # tissue panel only
        sizes = spot_sizes(adata_inj)
        for key, palette in colorings:
            plot_ad = adata_inj if key == "tissue" else adata
            plot_kwargs = {} if key != "tissue" else {"size": sizes}
            _, ax = plt.subplots(figsize=(PANEL, PANEL))
            sc.pl.umap(
                plot_ad,
                color=key, palette=palette, ax=ax, show=False,
                frameon=False, title=f"{name} — {key}", **plot_kwargs,
            )
            # display names may contain spaces/parens — slug for filenames
            slug = name.replace(" ", "_").replace("(", "").replace(")", "")
            plt.savefig(
                os.path.join(figdir, "umaps", f"{slug}_{key}.pdf"),
                bbox_inches="tight",
            )
            plt.close()
    print(f"Grid saved to {figdir}/{out_pdf}; panels in {figdir}/umaps/")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--figdir", default=os.path.join(TASK_DIR, "figures"))
    ap.add_argument("--methods", nargs="+", default=None,
                    help="subset of the 7 primary method names (default: all)")
    ap.add_argument("--new", action="store_true",
                    help="plot the colleague's new-methods grid instead "
                         "(results/new_methods, umap_grid_new_methods.pdf)")
    args = ap.parse_args()

    if args.new:
        methods = NEW_METHODS
        out_pdf = "umap_grid_new_methods.pdf"
    else:
        names = args.methods or [m[0] for m in METHODS]
        methods = [(m[0], m[1]) for m in METHODS if m[0] in names]
        out_pdf = "umap_grid.pdf"
    run_grid(methods, out_pdf, args.figdir)


if __name__ == "__main__":
    main()
