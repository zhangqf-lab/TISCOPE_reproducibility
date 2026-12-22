"""Prepare the four cohorts, train on the healthy reference and map the held-out cells."""
import argparse
from pathlib import Path
from tiscope import TISCOPE_integration, TISCOPE_projection

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--project-only", action="store_true")
parser.add_argument("--gpu", type=int, default=0)
args = parser.parse_args()
dest = Path("../results")
dest.mkdir(exist_ok=True)
import pandas as pd
import numpy as np
import anndata as ad
import scanpy as sc
import scipy as sci
import squidpy as sq
import gc

adata_=sc.read_h5ad('../../../data/external/figure5/adata_Zhuang-ABCA.h5ad')
adata_.obs['batch']=adata_.obs['brain_section_label'].copy()
adata_.obs['batch']=adata_.obs['batch'].astype('category')
adata_.obs['tissue']=adata_.obs['parcellation_division'].copy()
metadata=adata_.obs.copy()

adata1=sc.read_h5ad('../../../data/external/figure5/Zhuang-ABCA-1-raw.h5ad')
adata1.var.index=[i.upper() for i in adata1.var.gene_symbol]

adata2=sc.read_h5ad('../../../data/external/figure5/Zhuang-ABCA-2-raw.h5ad')
adata2.var.index=[i.upper() for i in adata2.var.gene_symbol]

adata3=sc.read_h5ad('../../../data/external/figure5/Zhuang-ABCA-3-raw.h5ad')
adata3.var.index=[i.upper() for i in adata3.var.gene_symbol]

adata4=sc.read_h5ad('../../../data/external/figure5/Zhuang-ABCA-4-raw.h5ad')
adata4.var.index=[i.upper() for i in adata4.var.gene_symbol]


adata_merfish = ad.concat([adata1,adata2,adata3,adata4], join="inner",label='Allen_dataset',
                           keys=['Zhuang-ABCA-1','Zhuang-ABCA-2','Zhuang-ABCA-3','Zhuang-ABCA-4'])
adata_merfish=adata_merfish[metadata.index]
adata_merfish.obs=metadata.loc[adata_merfish.obs.index].copy()

adata_merfish.obs['Group']='ref'
adata_merfish.obs.loc[adata_merfish[adata_merfish.obs.dataset.isin(['Zhuang-ABCA-2','Zhuang-ABCA-4'])].obs.index,'Group']='query'

adata_merfish.obsm['spatial']=adata_[adata_merfish.obs.index].obsm['spatial'].copy()
adata_merfish.X=sci.sparse.csr_matrix(adata_merfish.X)
adata_merfish.obs['tissue']=adata_merfish.obs['parcellation_division'].copy()

del adata_
del metadata
del adata1
del adata2
del adata3
del adata4
gc.collect()


adata_cns=sc.read_h5ad('../../../data/external/figure5/mouse_cns/adata.h5ad')
adata_cns.obs['tissue']=adata_cns.obs['Main_molecular_tissue_region'].copy()
adata_cns.obs['Group']='ref'

adata_xenium=sc.read('../../../data/external/figure5/adata_multisection_nuclei_r1_with_annotations.h5ad')
adata_xenium.var.index=[i.upper() for i in adata_xenium.var.index]
adata_xenium.X=sci.sparse.csr_matrix(adata_xenium.raw.X)
adata_xenium.obs['tissue']=adata_xenium.obs['region_level2'].copy()
adata_xenium.obs['batch']='Xenium'
adata_xenium.obs['Group']='ref'


adata_gbm=sc.read('../../../data/external/figure5/GSE266969/adata.h5ad')
adata_gbm.obs_names_make_unique()
adata_gbm.var.index=[i.upper() for i in adata_gbm.var.index]
adata_gbm.obs['Group']='query'



adata = ad.concat([adata_merfish,adata_cns,adata_xenium,adata_gbm], join="inner",label='dataset',keys=['Allen','CNS','10X','GBM'])
# The historical panel is the ordered intersection across all cohorts, including the queries.
# Fix it independently of the collection of query cells in this run.
genes = Path("features.txt").read_text(encoding="utf-8").splitlines()
if len(genes) != 90 or len(set(genes)) != 90:
    raise ValueError("Expected the 90 ordered mouse atlas features")
missing = pd.Index(genes).difference(adata.var_names)
if len(missing):
    raise ValueError(f"Missing study features {missing.tolist()}")
adata = adata[:, genes].copy()
adata.obs['batch']=adata.obs['batch'].astype('category')

del adata_merfish
del adata_cns
del adata_xenium
del adata_gbm
gc.collect()

sc.pp.normalize_total(adata)
sc.pp.log1p(adata)


adata_ref=adata[adata.obs.Group.isin(['ref'])].copy()
adata_query=adata[adata.obs.Group.isin(['query'])].copy()


if not adata_ref.obs_names.is_unique or not adata_query.obs_names.is_unique:
    raise ValueError("Check cell IDs before fitting")
if not adata_ref.obs_names.intersection(adata_query.obs_names).empty or "GBM" in set(adata_ref.obs.dataset):
    raise ValueError("Unexpected reference/query overlap or GBM cells in the training reference")
if args.project_only:
    adata_ref = sc.read_h5ad(dest / "adata.h5ad")
else:
    adata_ref = TISCOPE_integration(adata_ref, GPU=args.gpu, outdir=str(dest), verbose=True)
if not adata_ref.var_names.equals(adata_query.var_names):
    raise ValueError("Reference/query feature order mismatch")
TISCOPE_projection(adata_query, adata_ref, model_path=str(dest), outdir=str(dest),
                   GPU=args.gpu, outfile="adata_projection_v2.h5ad")
