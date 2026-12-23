"""Shared figure helpers for projection-evaluation plots.

Migrated from ../projection_metrics_ablation/plot_projection_metrics.py and
../projection_comparison/plot_AB_projection_multiseed.py (2026-08-24): the
grouped metric-bar figure, the row-normalized confusion matrix (standalone
figure or panel on a caller-supplied axis), Scanpy-UMAP legend sharing and
deterministic-UMAP-if-absent, plus the shared style. Style contract
(visualization.md): Helvetica, pdf.fonttype 42, 300 dpi, tight bbox, one
figure per pdf; Blues row-normalized confusion with only cells > ANNOT_THRESH
annotated; vector-friendly UMAP points.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
import seaborn as sns  # noqa: E402
from scanpy.plotting import palettes as sc_palettes  # noqa: E402

sc._settings.settings._vector_friendly = True  # visualization.md (5)

# csv column -> axis label (metric subset shown in the bar figure); F1 macro
# since 2026-08-24 (was weighted, projection_metrics_ablation)
BAR_METRICS = [("acc", "Accuracy"), ("f1_macro", "F1 (macro)"),
               ("ari", "ARI"), ("nmi", "NMI")]
ANNOT_THRESH = 0.1  # visualization.md (3): annotate confusion cells above

# AB (Brain Aging Spatial Atlas) tissue-panel convention (2026-09-14): this
# fixed category order + scanpy default_20, for compatibility with the
# established AB figures — sorted-union order and/or matplotlib's prop cycle
# (scanpy's palette=None default for <=10 categories) would re-color them.
AB_TISSUE_ORDER = [
    "corpus callosum",
    "pia mater",
    "striatum",
    "olfactory region",
    "brain ventricle",
    "cortical layer V",
    "cortical layer VI",
    "cortical layer II/III",
]
AB_TISSUE_PALETTE = list(sc_palettes.default_20[: len(AB_TISSUE_ORDER)])


def apply_paper_style():
    """visualization.md (4): Helvetica, pdf text kept editable (fonttype 42)."""
    plt.rcParams["font.family"] = "Helvetica"
    plt.rcParams["pdf.fonttype"] = 42


def save_pdf(fig, out_path):
    """visualization.md (4): 300 dpi pdf with tight bbox; closes nothing."""
    fig.savefig(out_path, dpi=300, bbox_inches="tight")


def plot_grouped_bar(df, out_path, colors=None):
    """One bar per df row for each BAR_METRICS metric; value labels on top.

    colors: optional sequence cycled across rows (task-specific, e.g. full
    model vs grays, or one blue per seed); None -> matplotlib default cycle.
    """
    n_rows = len(df)
    x = np.arange(len(BAR_METRICS))
    width = 0.8 / n_rows

    fig, ax = plt.subplots(figsize=(1.8 + 1.4 * len(BAR_METRICS), 3.4))
    for i, (name, row) in enumerate(df.iterrows()):
        vals = [row[c] for c, _ in BAR_METRICS]
        pos = x + (i - (n_rows - 1) / 2) * width
        color = colors[i % len(colors)] if colors is not None else None
        bars = ax.bar(pos, vals, width, label=name, color=color)
        for b, val in zip(bars, vals):
            ax.annotate(f"{val:.2f}", (b.get_x() + b.get_width() / 2, val),
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [lab for _, lab in BAR_METRICS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    # legend above the axes (2026-08-30): in-axes loc="best" overlapped the
    # bars / value labels once figures carried 4 methods
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02),
              ncols=n_rows)
    save_pdf(fig, out_path)
    plt.close(fig)


def plot_confusion_panel(cm, labels, ax=None, title=None,
                         show_col_labels=True, out_path=None):
    """Row-normalized confusion matrix: Blues, square, vmin/vmax 0-1,
    seaborn built-in annot via a string array blanking cells <= ANNOT_THRESH.

    ax=None -> standalone square figure (n*0.6 inch per side, saved to
    out_path and closed); otherwise drawn on the caller's axis, with
    predicted-label ticks only when show_col_labels (shared-column grids).
    Returns the axis.
    """
    n = len(labels)
    standalone = ax is None
    if standalone:
        if out_path is None:
            raise ValueError("out_path is required when ax is None")
        fig, ax = plt.subplots(figsize=(n * 0.6, n * 0.6))

    annot = np.array([[f"{v:.2f}" if v > ANNOT_THRESH else "" for v in row]
                      for row in cm])
    sns.heatmap(cm, cmap="Blues", vmin=0, vmax=1, square=True, annot=annot,
                fmt="", xticklabels=labels if show_col_labels else False,
                yticklabels=labels, ax=ax)

    if title:
        ax.set_title(title)
    ax.set_ylabel("True label")
    if show_col_labels:
        ax.set_xlabel("Predicted label")
        plt.setp(ax.get_xticklabels(), rotation=90)
    else:
        ax.set_xlabel("")
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
    plt.setp(ax.get_yticklabels(), rotation=0)

    if standalone:
        save_pdf(fig, out_path)
        plt.close(fig)
    return ax


def align_grid_categories(items, categories=None):
    """Category + color consistency for shared-legend UMAP grids (2026-09-13).

    items: [(adata, col), ...] — the rows of one grid; every panel in a grid
    column shares one legend, so the same category must map to the same color
    in every row. scanpy assigns colors positionally
    (zip(obs[col].cat.categories, uns[f"{col}_colors"]) and reuses stored uns
    colors when palette=None), so per-row category order or stale uns colors
    from earlier pipeline plots silently re-color categories across rows.
    For each column: collect one conventional ordered category list
    (categories[col] if given, else the sorted union of observed values),
    cast every row's obs[col] to a categorical with that order, and drop
    uns[f"{col}_colors"] so identical default colors are re-derived per row.
    """
    by_col = {}
    for adata, col in items:
        by_col.setdefault(col, []).append(adata)
    for col, adatas in by_col.items():
        order = (categories or {}).get(col)
        if order is None:
            order = sorted({str(v) for adata in adatas
                            for v in adata.obs[col].astype(str)})
        else:  # explicit conventional order must cover every observed value
            missing = ({str(v) for adata in adatas
                        for v in adata.obs[col].astype(str)}
                       - set(order))
            if missing:
                raise ValueError(
                    f"explicit categories for {col!r} do not cover "
                    f"{sorted(missing)}; values outside the order would "
                    "silently become NaN-gray points"
                )
        for adata in adatas:
            adata.obs[col] = pd.Categorical(adata.obs[col].astype(str),
                                            categories=order)
            adata.uns.pop(f"{col}_colors", None)
        print(f"[align] {col}: {', '.join(order)}")


def plot_umap_confusion_grid(rows, umap_cols, out_path, confusion_width=2.0,
                             categories=None, palettes=None, panel_size=4.0):
    """Composite projection-evaluation figure: one row per entry of rows
    (seeds, models, ...) with a UMAP panel per umap_cols entry plus a
    row-normalized confusion panel in a wider final column (the
    plot_AB_projection_multiseed.py layout, moved here 2026-08-24).

    Layout (2026-09-14): a (r+2) x (c+1) axes grid whose very thin spineless
    first row carries the shared column titles (the umap_cols kinds plus
    "confusion"), whose very thin spineless first column carries the shared
    vertical row titles (rows names), and whose bottom row carries one shared
    UMAP legend per column, captured from the first row. Panel titles are
    therefore empty — the shared headers replace them. tight_layout is
    deliberately not called: it would resize the UMAP panels around the long
    bottom legends (and it never sees the free-text shared titles, which sit
    on empty axes); save_pdf's tight bbox crops the canvas instead.

    rows: [{"name": ..., "adata": ..., "confusion": cm, "labels": [...]}, ...];
    each adata must already carry X_umap (ensure_umap) and the obs columns
    named in umap_cols — adatas using different column names (e.g. per-method
    ref/query columns) must be normalized by the caller before plotting.
    umap_cols: [(column title, obs column), ...]. Each column's categories
    are unified across rows and stored uns colors dropped before plotting
    (align_grid_categories, 2026-09-13) so the shared per-column legends hold
    in every row. categories / palettes: optional {obs col: ...} overrides —
    a fixed conventional category order (e.g. AB_TISSUE_ORDER) and the
    matching explicit sc.pl.umap palette (AB_TISSUE_PALETTE; default_20
    differs from scanpy's palette=None prop-cycle choice, 2026-09-14).
    panel_size: data-panel edge length in inches. All rows' adatas are held
    in memory while the figure is drawn.
    """
    if not umap_cols:
        raise ValueError("umap_cols must name at least one UMAP column")
    n_rows, n_umap = len(rows), len(umap_cols)
    n_cols = n_umap + 1

    # one legend per column: align categories + strip stored uns colors
    align_grid_categories(
        [(row["adata"], col) for row in rows for _, col in umap_cols],
        categories=categories,
    )

    # Ratio units are inches: thin title row/col, square panels, wider
    # confusion column for the long labels, shorter legend row (legends taller
    # than their axes overflow harmlessly into save_pdf's tight bbox). Gaps
    # are set in inches and converted to the wspace/hspace fractions (each is
    # relative to a different average cell size), so horizontal and vertical
    # panel gaps match at 0.3 in (2026-09-14).
    title_pad, legend_h, gap = 0.5, 1.2, 0.3
    width_ratios = ([title_pad] + [panel_size] * n_umap
                    + [panel_size * confusion_width])
    height_ratios = [title_pad] + [panel_size] * n_rows + [legend_h]
    wspace = gap / (sum(width_ratios) / (n_cols + 1))
    hspace = gap / (sum(height_ratios) / (n_rows + 2))

    # font.size bump covers titles, axis labels and the tick labels created
    # at save time; draw_legend pins the legend font so legends stay small
    # (2026-09-14). Whole body inside the context — text sizes resolve at
    # artist creation / draw, both of which happen before save_pdf returns.
    with plt.rc_context({"font.size": 12}):
        fig, axes = plt.subplots(
            n_rows + 2,
            n_cols + 1,
            squeeze=False,
            figsize=(sum(width_ratios) + n_cols * gap,
                     sum(height_ratios) + (n_rows + 1) * gap),
            gridspec_kw={
                "width_ratios": width_ratios,
                "height_ratios": height_ratios,
                "left": 0.005, "right": 0.995, "bottom": 0.005, "top": 0.995,
                "wspace": wspace, "hspace": hspace,
            },
        )
        shared_legends = [None] * n_umap

        # shared headers on the spineless thin row/column; 19.5 = 1.5x the
        # 13pt of the previous revision (2026-09-14)
        headers = [kind for kind, _ in umap_cols] + ["confusion"]
        axes[0, 0].axis("off")
        for ax, text in zip(axes[0, 1:], headers):
            ax.axis("off")
            ax.text(0.5, 0.0, text, ha="center", va="bottom",
                    fontsize=19.5, fontweight="bold")
        for ax, row in zip(axes[1:n_rows + 1, 0], rows):
            ax.axis("off")
            ax.text(0.5, 0.5, row["name"], ha="center", va="center",
                    rotation=90, fontsize=19.5, fontweight="bold")

        for r, row in enumerate(rows):
            for c, (_, col) in enumerate(umap_cols):
                ax = axes[r + 1, c + 1]
                sc.pl.umap(row["adata"], color=col, ax=ax, show=False,
                           title="",
                           palette=(None if palettes is None
                                    else palettes.get(col)))
                handles, labels = remove_and_capture_legend(ax)
                if r == 0:
                    shared_legends[c] = (handles, labels)

            plot_confusion_panel(
                row["confusion"],
                row["labels"],
                ax=axes[r + 1, n_cols],
                show_col_labels=(r == n_rows - 1),
            )

        # legends for the UMAP columns; nothing belongs under the title
        # column or the confusion column. Kind titles dropped from the
        # legends themselves — the column headers carry them now.
        axes[n_rows + 1, 0].axis("off")
        axes[n_rows + 1, n_cols].axis("off")
        for c in range(n_umap):
            handles, labels = shared_legends[c] or ([], [])
            draw_legend(axes[n_rows + 1, c + 1], handles, labels)

        save_pdf(fig, out_path)
    plt.close(fig)


def legend_ncols(labels):
    """Choose legend columns from category-label length, so long legends grow
    vertically instead of overlapping horizontally (~4 chars -> 4 columns,
    ~5 -> 3, ~8 -> 2, longer -> 1)."""
    if not labels:
        return 1
    max_len = max(len(str(label)) for label in labels)
    return max(1, min(len(labels), 4, 16 // max(1, max_len)))


def remove_and_capture_legend(ax):
    """Remove a Scanpy legend from its axis; return (handles, labels)."""
    legend = ax.get_legend()
    if legend is None:
        return [], []

    labels = [text.get_text() for text in legend.get_texts()]
    handles = getattr(legend, "legend_handles", None)
    if handles is None:  # matplotlib < 3.9
        handles = getattr(legend, "legendHandles", [])
    legend.remove()
    return list(handles), labels


def draw_legend(ax, handles, labels, title=None):
    """Draw one shared legend on a dedicated axis (axis is turned off).
    title default None since 2026-09-14: grid columns now carry a header, so
    the legend itself no longer repeats the column title. fontsize pinned at
    10 so legends stay small when the caller bumps the figure font (e.g. the
    rc_context in plot_umap_confusion_grid, 2026-09-14)."""
    ax.axis("off")
    if not handles:
        return
    ax.legend(handles, labels, title=title, loc="upper left", frameon=False,
              ncols=legend_ncols(labels), fontsize=10)


def ensure_umap(adata, latent_key, neighbors_key="eval", random_state=0):
    """Return adata with X_umap, computing a deterministic UMAP from
    latent_key when absent (the projection_comparison/04_evaluate.py
    convention)."""
    if "X_umap" not in adata.obsm:
        print("X_umap absent; computing deterministic evaluation UMAP.")
        sc.pp.neighbors(adata, use_rep=latent_key, key_added=neighbors_key,
                        random_state=random_state)
        sc.tl.umap(adata, neighbors_key=neighbors_key,
                   random_state=random_state)
    return adata
