import os

import scanpy as sc
from anutils.scutils.external.integration import scalex
from anutils import seed_everything
from glob import glob


SLIDES = [
    "HumanLiverCancerPatient1_region_0",
    "Xenium_V1_hLung_cancer_section_outs",
    "Xenium_V1_humanLung_Cancer_FFPE_outs",
    "Xenium_V1_hKidney_cancer_section_outs",
]
ROOTDIR = "/data3/ningweixi/spatial/novae/download/datasets--MICS-Lab--novae/snapshots/99cfdd961aadc9b87d8825c2cf14cc254b0d8f69/human"


def main():
    slide_adata_paths = [glob(os.path.join(ROOTDIR, "*", f"{slide}*.h5ad"))[0] for slide in SLIDES]
    print("Slide adata paths:", slide_adata_paths)
    for slide_path in slide_adata_paths:
        slide_fname = os.path.basename(slide_path)
        outdir = os.path.join(os.path.dirname(slide_path), f"{slide_fname.replace('.h5ad', '')}_scalex_integration_renorm")
        print(f"Loading {slide_path}...")
        adata = sc.read_h5ad(slide_path)
        adata.X = adata.layers["counts"]
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        seed_everything(42)
        print("Running SCALEX integration...")
        scalex(adata, batch_key="slide_id", outdir=outdir, seed=42)
        print(f"SCALEX integration results saved to {outdir}")


if __name__ == "__main__":
    main()
