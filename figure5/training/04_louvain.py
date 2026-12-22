import scanpy as sc
import sys

sc.settings.verbosity = 3  # verbosity: errors (0), warnings (1), info (2), hints (3)

adata = sc.read_h5ad(
    "../results/adata_ref_query_v2.h5ad"
)

res = float(sys.argv[1])

print(f"Running Louvain clustering with resolution {res}")
sc.tl.louvain(adata, resolution=res, key_added="louvain", neighbors_key="TISCOPE")
louvain = adata.obs["louvain"]
louvain.to_csv(f"./louvain_res_{res}.csv")
