"""Plot study splits from one mouse atlas for Figure 5a–d."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import scanpy as sc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, default=Path("../../../artifacts/figure5/embedding.h5ad"))
    args = parser.parse_args()
    atlas = sc.read_h5ad(args.atlas)
    ref = atlas.obs["projection"] == "reference"
    healthy = atlas.obs["dataset"].isin(["Zhuang-ABCA-2", "Zhuang-ABCA-4"])
    gbm = atlas.obs["dataset"] == "GBM"
    if not ((ref.astype(int) + healthy.astype(int) + gbm.astype(int)) == 1).all():
        raise ValueError("Check the mouse reference and the two query groups")
    out = Path("figures")
    out.mkdir(exist_ok=True)
    panels = [
        ("a_reference", ref, "tissue", None),
        ("b_healthy_query", ref | healthy, "tissue", healthy),
        ("c_gbm_query", ref | gbm, "dataset", gbm),
        ("d_all_datasets", ref | healthy | gbm, "dataset", None),
    ]
    for name, keep, key, show in panels:
        subset = atlas[keep]
        fig = sc.pl.umap(subset, color=key, mask_obs=None if show is None else show[keep].to_numpy(),
                         size=.10, frameon=False, legend_fontsize=8, title="",
                         show=False, return_fig=True)
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
