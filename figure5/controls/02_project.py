"""Map the cross-tissue controls onto the newly fitted healthy MBSA reference."""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
from tiscope import TISCOPE_projection


def align(block, genes, name=None):
    if name:
        block.obs["dataset"] = name
    block.obs["tissue"] = block.obs["dataset"].astype(str)
    if "batch" not in block.obs or "spatial" not in block.obsm:
        raise ValueError("Each query needs obs.batch and obsm.spatial")
    block.obsm["spatial"] = np.asarray(block.obsm["spatial"])
    block.var_names = block.var_names.str.upper()
    missing = genes.difference(block.var_names)
    if len(missing) or not block.var_names.is_unique:
        raise ValueError(f"Check duplicate gene symbols and missing genes {missing.tolist()}")
    return block[:, genes].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heart", type=Path, help="Optional normalized, log1p-transformed mouse heart query")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    root = Path("../results")
    combined = ad.read_h5ad(root / "adata_ref_query_v2.h5ad")
    ref = combined[combined.obs["projection"] == "reference"].copy()
    del combined
    ref.obs["batch"] = ref.obs["batch"].astype("category").cat.remove_unused_categories()
    if ref.obs["tissue"].isna().any():
        raise ValueError("Harmonize reference labels before projection")
    out = Path("results")
    query = align(ad.read_h5ad(out / "adata_MOSTA_LISTA_all.h5ad"), ref.var_names)
    if args.heart:
        heart = align(ad.read_h5ad(args.heart), ref.var_names, "Heart")
        heart.obs["batch"] = "Heart_" + heart.obs["batch"].astype(str)
        query = ad.concat([query, heart], index_unique="-")
    query.obs_names_make_unique()
    query.obs["batch"] = query.obs["batch"].astype("category")
    if not query.var_names.equals(ref.var_names):
        raise ValueError("Unexpected change in gene order")
    TISCOPE_projection(query, ref, slice_name="batch", batch_name="batch", k=10,
                       model_path=str(root), outdir=str(out), GPU=args.gpu,
                       outfile="adata_projection_MOSTA_LISTA.h5ad")


if __name__ == "__main__":
    main()
