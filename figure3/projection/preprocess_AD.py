"""Prepare identical AD sections for the two spatial mappers."""
from pathlib import Path
import scanpy as sc
from scipy.sparse import csr_matrix

DATA_PATH = "../../../data/inputs/adata_ADmouse_counts.h5ad"
REF_BATCHES = ["ADmouse_9707_brain", "ADmouse_11351_brain",
               "ADmouse_9735_brain", "ADmouse_9498_brain"]      # control
QUERY_BATCHES = ["ADmouse_9494_brain", "ADmouse_11346_brain",
                 "ADmouse_9723_2_brain", "ADmouse_9723_brain"]  # disease


if __name__ == "__main__":
    dest = Path("results/AD/preprocess")
    dest.mkdir(exist_ok=True, parents=True)
    data = sc.read_h5ad(DATA_PATH)
    data.var_names_make_unique()
    for side, batches in (("ref", REF_BATCHES), ("query", QUERY_BATCHES)):
        block = data[data.obs.batch.isin(batches)].copy()
        assert set(block.obs.batch) == set(batches)
        block.obs = block.obs[["batch", "tissue", "group", "label"]].copy()
        block.obs["batch"] = block.obs.batch.astype("category").cat.remove_unused_categories()
        block.X = csr_matrix(block.layers["counts"], dtype="float32")
        block.layers["counts"] = block.X.copy()
        sc.pp.normalize_total(block, target_sum=1e4)
        sc.pp.log1p(block)
        block.obsm = {"spatial": block.obsm["spatial"].copy()}
        block.uns = {}
        block.write_h5ad(dest / f"adata_{side}.h5ad")
