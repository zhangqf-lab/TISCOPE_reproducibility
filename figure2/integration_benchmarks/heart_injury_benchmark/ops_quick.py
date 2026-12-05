"""Quick OPS-only pass (2026-09-03): 1 - overcorrection_score on X_umap.

Same protocol as evaluate_metrics.py (tiscope_utils.overcorrection_score,
n_neighbors=100, structure_condition labels) without the slow scib part, so
the OPS column can be reported while the scib jobs run. Values are identical
to the full eval's (deterministic).
"""

import os
import sys

import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "common_integration_evaluation",
    ),
)
from tiscope_utils import overcorrection_score

TASK_DIR = os.path.dirname(os.path.abspath(__file__))

METHODS = {
    "BANKSY": os.path.join(TASK_DIR, "results/BANKSY/adata.h5ad"),
    "CellCharter": os.path.join(TASK_DIR, "results/CellCharter/adata.h5ad"),
    "STAligner": os.path.join(TASK_DIR, "results/STAligner/adata.h5ad"),
    "CAST": "/data1/liyuzhe/SPACEX_results/benchmark/adata_CAST_Liulab_heart_emb_v3.h5ad",
    "SPACE": "/data1/liyuzhe/SPACEX_results/model/Liulab_heart_SPACE_v3/adata.h5ad",
    # NicheCompass swapped to the retrained v32 model (2026-09-09)
    "NicheCompass": "/data1/liyuzhe/SPACEX_results/benchmark/nichecompass/Liulab_heart_v32/sample_integration/09092026_204219/model/adata.h5ad",
    "TISCOPE": "/data1/liyuzhe/SPACEX_results/model/Liulab_heart_v3/adata.h5ad",
}


def main():
    rows = {}
    for method, h5ad in METHODS.items():
        adata = sc.read_h5ad(h5ad, backed="r")
        umap = np.asarray(adata.obsm["X_umap"], dtype=np.float32)
        labels = (
            adata.obs["structure"].astype(str) + "_" + adata.obs["condition"].astype(str)
        ).values
        adata.file.close()
        oc = overcorrection_score(umap, labels, n_neighbors=100)
        rows[method] = 1.0 - oc
        print(f"{method}: OPS = {rows[method]:.4f}", flush=True)
    pd.Series(rows, name="OPS").to_csv(
        os.path.join(TASK_DIR, "results/ops_quick.csv"), header=True
    )
    print("saved results/ops_quick.csv")


if __name__ == "__main__":
    main()
