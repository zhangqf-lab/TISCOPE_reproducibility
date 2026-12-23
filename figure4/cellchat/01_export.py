from pathlib import Path
Path("../results/CCI").mkdir(exist_ok=True, parents=True)
import pandas as pd
import numpy as np
import anndata as ad
import scanpy as sc
import scipy as sci
import squidpy as sq

adata=sc.read_h5ad('../results/adata_TM_anno.h5ad')

from Diff_CCI import diff_nhood_enrichment,plt_diff_nhood_enrichment,nhood_enrichment,plt_nhood_enrichment

sq.gr.spatial_neighbors(adata, library_key='batch', coord_type='generic', delaunay=True,)

for i in adata.obs.TM.cat.categories:
    print(i)
    adata_=adata[(adata.obs.TM.isin([i]))].copy()
    cc_id=i.split('|')[0].strip()
    if cc_id == 'Undefined':
        continue
    pd.DataFrame(adata_.X.T.toarray() if hasattr(adata_.X, 'toarray') else np.asarray(adata_.X).T,
                 index=adata_.var.index,
                 columns=adata_.obs.index).to_csv('../results/CCI/colitis_expr_{}.csv'.format(cc_id))
    adata_.obs.to_csv('../results/CCI/colitis_metadata_{}.csv'.format(cc_id))
    celltype_sum=pd.DataFrame(adata_.obs['Tier3'].value_counts())
    celltype_sub=celltype_sum[celltype_sum['count']>=10]
    nhood_enrichment(
        adata_,
        cluster_key='Tier3',
        only_inter = False,
        pvalues=True,
        n_jobs=20,
        n_perms=1000
    )
    df=adata_.uns['Tier3_nhood_enrichment']['enrichment']
    # df[df<=0]=0
    min_x=df.min().min()
    max_x=df.max().max()
    for j in df.index:
        for k in df.columns:
            df.loc[j,k]=(df.loc[j,k]-min_x)/(max_x-min_x)
    df=df.loc[celltype_sum.index,celltype_sum.index].copy()
    df.to_csv('../results/CCI/colitis_{}_prob.csv'.format(cc_id))
    celltype_sub.to_csv('../results/CCI/colitis_{}_size.csv'.format(cc_id))
    df_p=adata_.uns['Tier3_nhood_enrichment']['pvalue']
    df_p.to_csv('../results/CCI/colitis_{}_pval.csv'.format(cc_id))
