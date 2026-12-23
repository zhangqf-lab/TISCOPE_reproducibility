"""Shared projection-evaluation library: label transfer + figures.

Import as a package with the tasks/ directory on sys.path:
    from common_projection_evaluation import label_transfer_metrics
"""

from .label_transfer import (
    label_transfer_metrics,
    load_confusion_cache,
    load_metrics_csv,
    save_confusion_cache,
)
from .plotting import (
    AB_TISSUE_ORDER,
    AB_TISSUE_PALETTE,
    ANNOT_THRESH,
    BAR_METRICS,
    align_grid_categories,
    apply_paper_style,
    draw_legend,
    ensure_umap,
    legend_ncols,
    plot_confusion_panel,
    plot_grouped_bar,
    plot_umap_confusion_grid,
    remove_and_capture_legend,
    save_pdf,
)
