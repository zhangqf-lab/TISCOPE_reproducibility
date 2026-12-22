"""Restore the full feature space for score calculation, preserving the projected row order."""
from pathlib import Path
import anndata as ad
from scipy.sparse import csr_matrix

root = Path("../results")
atlas = ad.read_h5ad(root / "adata_w_meta.h5ad")
blocks = []
for src in [root / "full/adata.h5ad", Path("../../../data/external/figure6/NSCLC.h5ad")]:
    x = ad.read_h5ad(src)
    blocks.append(ad.AnnData(X=csr_matrix(x.X), obs=x.obs[[]].copy(), var=x.var[[]].copy()))
    del x
all_cells = ad.concat(blocks, join="outer", fill_value=0)
if not all_cells.obs_names.is_unique or not atlas.obs_names.is_unique:
    raise ValueError("Make cell names unique and consistent before merging")
if not atlas.obs_names.isin(all_cells.obs_names).all():
    raise ValueError("Unmatched projected cell identifiers")
aligned = all_cells[atlas.obs_names]
assert aligned.obs_names.equals(atlas.obs_names)
result = ad.AnnData(X=aligned.X.copy(), obs=atlas.obs.copy(), var=all_cells.var.copy(),
                    obsm=dict(atlas.obsm), uns=dict(atlas.uns))
result.write_h5ad(root / "adata_w_meta_full.h5ad")
