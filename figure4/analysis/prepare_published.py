"""Recover published annotation and optional normalized expression, without training."""
import argparse
from pathlib import Path
import shutil

import anndata as ad
import pandas as pd
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "data/figure4"
OUT = HERE.parent / "results"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--expression", action="store_true",
                    help="Also reconstruct the annotated tissue object from both study files")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    (OUT / "CCI").mkdir(exist_ok=True)
    target = OUT / "adata_TM_anno.h5ad"
    if target.exists():
        raise FileExistsError(f"{target} exists. Use a fresh release copy for a separate analysis.")
    for key, dest in [("tables", OUT), ("CellChat", OUT / "CCI")]:
        for path in (DATA / key).iterdir():
            if path.is_file() and not (dest / path.name).exists():
                shutil.copyfile(path, dest / path.name)
    annot = ad.read_h5ad(DATA / "annotation.h5ad")
    annot.obs.to_csv(OUT / "colitis_metadata.csv")
    if not args.expression:
        print("Annotation, RDS objects and tables prepared. Expression stages are disabled.")
        return
    cohorts = []
    for day, column in [(0, "Cell_ID"), (35, "cell_IDs")]:
        obj = ad.read_h5ad(DATA / f"adata_day{day}.h5ad")
        block = ad.AnnData(X=csr_matrix(obj.X),
                           obs=pd.DataFrame(index=obj.obs[column].astype(str).values),
                           var=obj.var.copy())
        cohorts.append(block)
        del obj
    combined = ad.concat(cohorts, join="inner")
    if not combined.obs_names.equals(annot.obs_names):
        if not combined.obs_names.is_unique or not annot.obs_names.is_unique:
            raise ValueError("Ambiguous cell identifiers")
        combined = combined[annot.obs_names].copy()
    assert combined.obs_names.equals(annot.obs_names)
    combined.obs = annot.obs.copy()
    combined.obsm = dict(annot.obsm)
    combined.uns = dict(annot.uns)
    combined.write_h5ad(target)


if __name__ == "__main__":
    main()
