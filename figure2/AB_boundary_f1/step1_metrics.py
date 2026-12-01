"""Step 1: boundary F1 for TISCOPE vs no-reconstruction ablation on AB (Aging Brain MERFISH).

AB = BrainAgingSpatialAtlas, ages 4wk+24wk, 18 slices, 184,584 cells, GT = obs['tissue']
(8 classes). Inputs are the existing integration results (SPACEX is the previous
name of TISCOPE; its AB run is reused as-is).

Outputs: results/boundary_f1_summary.csv (per method x k, micro P/R/F1 + counts),
results/boundary_f1_per_slice.csv.
"""

from pathlib import Path

import pandas as pd
import scanpy as sc

from boundary_f1 import boundary_f1

HERE = Path(__file__).parent
TISCOPE_H5AD = "/data1/liyuzhe/SPACEX_results/model/AB/adata_results.h5ad"
NORECON_H5AD = "/data3/ningweixi/projects/202604_rebuttal/tasks/ablation_study_AB/results/training_wo_recon/adata.h5ad"  # published-X retrain (2026-10-17; was legacy per-pool-normalized AB_no_recon)

TISSUE_KEY = "tissue"
SLICE_KEY = "batch"
SPATIAL_KEY = "spatial"
K_SWEEP = [5, 10, 15, 20]
K_HEADLINE = 20
NORECON_CLUSTER_KEY = "louvain_no_recon"
NORECON_LOUVAIN_RES = 0.140625  # colleague-tuned: 8 clusters == n tissue classes
NORECON_NEIGHBORS_KEY = "TISCOPE"

sc.settings.verbosity = 2
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)


def to_row(method, cluster_key, k, res):
    return {
        "method": method,
        "cluster_key": cluster_key,
        "k": k,
        "Boundary_Precision": res["Boundary_Precision"],
        "Boundary_Recall": res["Boundary_Recall"],
        "Boundary_F1": res["Boundary_F1"],
        "Macro_Boundary_F1": res.get("Macro_Boundary_F1"),
        "TP": res["TP"],
        "FP": res["FP"],
        "FN": res["FN"],
        "TN": res["TN"],
        "N_Cells_Evaluated": res["N_Cells_Evaluated"],
    }


def main():
    rows, per_slice_rows = [], []

    # --- TISCOPE (full model, labels as stored in the run) ---
    adata_t = sc.read(TISCOPE_H5AD)
    print(f"TISCOPE: {adata_t.n_obs} cells, louvain clusters: {adata_t.obs['louvain'].nunique()}")
    for k in K_SWEEP:
        res = boundary_f1(
            adata_t, tissue_key=TISSUE_KEY, cluster_key="louvain",
            spatial_key=SPATIAL_KEY, n_neighbors=k, slice_key=SLICE_KEY, return_per_slice=True,
        )
        rows.append(to_row("TISCOPE", "louvain", k, res))
        if k == K_HEADLINE:
            per_slice_rows.append(res["per_slice"].assign(method="TISCOPE", k=k))

    # sanity check: tissue against itself must be perfect
    adata_t.obs["_tissue_copy"] = adata_t.obs[TISSUE_KEY]
    sanity = boundary_f1(
        adata_t, tissue_key=TISSUE_KEY, cluster_key="_tissue_copy",
        spatial_key=SPATIAL_KEY, n_neighbors=K_HEADLINE, slice_key=SLICE_KEY,
    )
    print(f"sanity (tissue vs itself, k={K_HEADLINE}): F1={sanity['Boundary_F1']:.4f}")
    assert sanity["Boundary_F1"] == 1.0, "sanity check failed"
    del adata_t

    # --- no-reconstruction ablation (re-clustered at the tuned resolution) ---
    adata_n = sc.read(NORECON_H5AD)
    print(f"no_recon: {adata_n.n_obs} cells")
    if NORECON_CLUSTER_KEY not in adata_n.obs:
        sc.tl.louvain(
            adata_n, resolution=NORECON_LOUVAIN_RES,
            neighbors_key=NORECON_NEIGHBORS_KEY, key_added=NORECON_CLUSTER_KEY,
        )
    print(f"no_recon clusters: {adata_n.obs[NORECON_CLUSTER_KEY].nunique()}")
    # persist labels so step2 uses the exact clustering evaluated here
    adata_n.obs[[NORECON_CLUSTER_KEY]].to_csv(RESULTS / "norecon_cluster_labels.csv")
    for k in K_SWEEP:
        res = boundary_f1(
            adata_n, tissue_key=TISSUE_KEY, cluster_key=NORECON_CLUSTER_KEY,
            spatial_key=SPATIAL_KEY, n_neighbors=k, slice_key=SLICE_KEY, return_per_slice=True,
        )
        rows.append(to_row("no_recon", NORECON_CLUSTER_KEY, k, res))
        if k == K_HEADLINE:
            per_slice_rows.append(res["per_slice"].assign(method="no_recon", k=k))

    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "boundary_f1_summary.csv", index=False)
    pd.concat(per_slice_rows, ignore_index=True).to_csv(RESULTS / "boundary_f1_per_slice.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
