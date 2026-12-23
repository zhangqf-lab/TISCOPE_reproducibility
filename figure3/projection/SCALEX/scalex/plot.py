#!/usr/bin/env python
"""
# Author: Xiong Lei
# Created Time : Thu 16 Jul 2020 07:24:49 PM CST

# File Name: plot.py
# Description:

"""
import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt
import seaborn as sns

            
            
def embedding(
        adata, 
        color='cell_type', 
        color_map=None, 
        groupby='batch', 
        groups=None, 
        cond2=None, 
        v2=None, 
        save=None, 
        legend_loc='right margin', 
        legend_fontsize=None, 
        legend_fontweight='bold', 
        sep='_', 
        basis='X_umap',
        size=20,
        wspace=0.5,
        n_cols=4,
        show=True,
        **kwargs
    ):
    """
    plot separated embeddings with others as background
    
    Parameters
    ----------
    adata
        AnnData
    color
        meta information to be shown
    color_map
        specific color map
    groupby
        condition which is based-on to separate
    groups
        specific groups to be shown
    cond2
        another targeted condition
    v2
        another targeted values of another condition
    basis
        embeddings used to visualize, default is X_umap for UMAP
    size
        dot size on the embedding
    """
    
    if groups is None:
        _groups = adata.obs[groupby].astype('category').cat.categories
    else:
        _groups = groups

    # Create subplots
    n_plots = len(_groups)
    n_rows = (n_plots + n_cols - 1) // n_cols  # Calculate number of rows
    figsize = 4
    # wspace = 0.5
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * figsize + figsize * wspace * (n_cols - 1), n_rows * figsize)) #(5*n_cols+5, 5*n_rows))

    for j, ax in enumerate(axes.flatten()):
        if j < n_plots:
            b = _groups[j]
            # order = adata.obs[color].astype('category').cat.categories.tolist()
            adata.obs['tmp'] = adata.obs[color].astype(str)
            adata.obs.loc[adata.obs[groupby]!=b, 'tmp'] = ''
            if cond2 is not None:
                adata.obs.loc[adata.obs[cond2]!=v2, 'tmp'] = ''
                groups = list(adata[(adata.obs[groupby]==b) & 
                                    (adata.obs[cond2]==v2)].obs[color].astype('category').cat.categories.values)
                size = max(size, 12000/len(adata[(adata.obs[groupby]==b) & (adata.obs[cond2]==v2)]))
            else:
                groups = list(adata[adata.obs[groupby]==b].obs[color].astype('category').cat.categories.values)
                size = max(size, 12000/len(adata[adata.obs[groupby]==b]))
            adata.obs['tmp'] = adata.obs['tmp'].astype('category')
            if color_map is not None:
                palette = [color_map[i] if i in color_map else 'gray' for i in adata.obs['tmp'].cat.categories]
            else:
                palette = None

            title = b if cond2 is None else v2+sep+b

            # order = [c for c in order if c in adata.obs['tmp'].cat.categories] + [c for c in adata.obs['tmp'].cat.categories if c not in order]
            # adata.obs['tmp'] = adata.obs['tmp'].cat.reorder_categories(order)
            ax = sc.pl.embedding(adata, color='tmp', basis=basis, groups=groups, ax=ax, title=title, palette=palette, size=size, 
                    legend_loc=legend_loc, legend_fontsize=legend_fontsize, legend_fontweight=legend_fontweight, wspace=wspace, show=False, **kwargs)
            # ax.set_aspect('equal')
            # ax.set_aspect('equal', adjustable='box')
            
            del adata.obs['tmp']
            del adata.uns['tmp_colors']
        else:
            fig.delaxes(ax)

    plt.subplots_adjust(wspace=wspace)


    if save:
        plt.savefig(save, bbox_inches='tight')
