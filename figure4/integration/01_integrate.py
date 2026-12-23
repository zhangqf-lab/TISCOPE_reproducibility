"""Build the two-cohort colitis object and integrate with the standard TISCOPE package."""
from pathlib import Path
from tiscope import TISCOPE_integration

Path("../results").mkdir(exist_ok=True)
import pandas as pd
import numpy as np
import anndata as ad
import scanpy as sc
import scipy as sci
import squidpy as sq
import gc

adata1=sc.read('../../../data/figure4/adata_day0.h5ad')
adata1.X=sci.sparse.csr_matrix(adata1.X)
adata1.obs.index=adata1.obs['Cell_ID'].copy()
adata1.obsm['spatial']=adata1.obs[['x','y']].values.copy()
adata1.obs['batch']=adata1.obs['Slice_ID'].copy()

adata2=sc.read('../../../data/figure4/adata_day35.h5ad')
adata2.X=sci.sparse.csr_matrix(adata2.X)
adata2.obs.index=adata2.obs['cell_IDs'].copy()
adata2.obsm['X_spatial']=adata2.obs[['x','y']].values.copy()
adata2.obsm['spatial']=adata2.obs[['x','y']].values.copy()
adata2.obs['batch']=adata2.obs['Slice_ID'].copy()


adata = ad.concat([adata1,adata2], join="inner",label='dataset',keys=['day0-21','day35'])

del adata1
del adata2
gc.collect()


adata.obs['batch'] = adata.obs['batch'].astype('category')
adata.obs.to_csv('../results/metadata.csv')
TISCOPE_integration(adata, GPU=0, outdir='../results', verbose=True)
