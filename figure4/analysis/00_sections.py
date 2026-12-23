"""Draw the overall atlas, disease-state overlays and the five study sections."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import scanpy as sc

SECTIONS = {
    "Healthy": "082421_D0_m6_1_slice_2",
    "DSS3": "092421_D3_m3_1_slice_1",
    "DSS9": "100221_D9_m5_1_slice_2",
    "DSS21": "082421_D21_m1_1_slice_1",
    "DSS35": "072523_D35_m6_1_slice_2",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, default=Path("../../../data/figure4/annotation.h5ad"))
    args = parser.parse_args()
    obj = sc.read_h5ad(args.atlas)
    out = Path("figures")
    out.mkdir(exist_ok=True)
    for key in ("TM", "Sample_type", "Mouse_ID", "Tier3", "batch"):
        fig = sc.pl.umap(obj, color=key, size=.25, frameon=False, legend_fontsize=6,
                         show=False, return_fig=True)
        fig.savefig(out / f"colitis_{key}.pdf", bbox_inches="tight", dpi=300)
        plt.close(fig)
    for condition, batch in SECTIONS.items():
        mask = obj.obs["Sample_type"] == condition
        subset = obj[obj.obs["batch"] == batch]
        if not mask.any() or not subset.n_obs or not (subset.obs["Sample_type"] == condition).all():
            raise ValueError(f"Check study condition and slice labels for {batch}")
        fig = sc.pl.umap(obj, color="TM", mask_obs=mask, size=.25, title=condition,
                         frameon=False, legend_loc=None, show=False, return_fig=True)
        fig.savefig(out / f"umap_{condition}.pdf", bbox_inches="tight", dpi=300)
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
        for key, ax in zip(("TM", "Tier3"), axes):
            sc.pl.spatial(subset, color=key, title=f"{condition} · {key}", show=False,
                          frameon=False, spot_size=8, legend_fontsize=5, ax=ax)
        fig.savefig(out / f"spatial_{batch}.pdf", bbox_inches="tight", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
