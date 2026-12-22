"""Assemble annotation columns by cell ID without loading atlas expression or embeddings."""
from pathlib import Path

import h5py
import pandas as pd
from anndata.io import read_elem
from anndata.utils import make_index_unique

ROOT = Path("../../../data/external/figure5")
OUT = Path("../results")


def read_obs(name, columns, make_unique=False):
    with h5py.File(ROOT / name, "r") as handle:
        frame = handle["obs"]
        ids = pd.Index(read_elem(frame[frame.attrs["_index"]])).astype(str)
        if make_unique:
            ids = make_index_unique(ids)
        if not ids.is_unique:
            raise ValueError(f"Ambiguous cell IDs in {name}")
        data = {key: read_elem(frame[key]) for key in columns}
    return pd.DataFrame(data, index=ids)


def main():
    allen = read_obs("adata_Zhuang-ABCA.h5ad", ["parcellation_division", "dataset"])
    allen.rename(columns={"dataset": "abca_cohort"}, inplace=True)
    cns = read_obs("mouse_cns/adata.h5ad", ["Main_molecular_tissue_region"])
    xenium = read_obs("adata_multisection_nuclei_r1_with_annotations.h5ad", ["region_level2"])
    gbm = read_obs("GSE266969/adata_cc_anno.h5ad", ["cc", "cc_anno"], make_unique=True)
    celltype = read_obs("GSE266969/adata_celltype.h5ad", ["celltype"], make_unique=True)
    gbm = gbm.join(celltype, how="left", validate="one_to_one")
    if gbm["celltype"].isna().all():
        raise ValueError("No matching GBM cell-type annotations")
    meta = pd.concat([allen, cns, xenium, gbm], verify_integrity=True)
    OUT.mkdir(exist_ok=True)
    meta.to_csv(OUT / "metadata.csv", index_label="cell_id")


if __name__ == "__main__":
    main()
