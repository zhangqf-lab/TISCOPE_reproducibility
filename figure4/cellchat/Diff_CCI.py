from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from itertools import combinations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from squidpy._constants._pkg_constants import Key
from squidpy._docs import d
from squidpy.gr._utils import _assert_categorical_obs, _assert_connectivity_key
from tqdm.auto import tqdm


def _remove_intra_cluster_links(labels, adjacency):
    target_labels = np.array(labels.iloc[adjacency.indices])
    source_labels = np.array(
        labels.iloc[np.repeat(np.arange(adjacency.indptr.shape[0] - 1), np.diff(adjacency.indptr))]
    )

    inter_cluster_mask = (source_labels != target_labels).astype(int)

    adjacency.data *= inter_cluster_mask
    adjacency.eliminate_zeros()

    return adjacency

def _observed_n_clusters_links(adj, labels, symmetric=True):
    labels_unique = labels.cat.categories
    obs = np.zeros((len(labels_unique), len(labels_unique)))
    for i, l1 in enumerate(labels_unique):
        total_cluster_links = adj[labels == l1]

        for j, l2 in enumerate(labels_unique):
            other_cluster_links = total_cluster_links[:, labels == l2]

            if not symmetric:
                obs[i, j] = np.sum(other_cluster_links) / np.sum(total_cluster_links)
            else:
                obs[i, j] = np.sum(other_cluster_links)
    obs = pd.DataFrame(obs, columns=labels_unique, index=labels_unique)
    return obs


def _expected_n_clusters_links(adj, labels, only_inter=False, symmetric=True):
    labels_unique = labels.cat.categories
    degrees = np.array([np.mean(np.sum(adj, axis=1))] * adj.shape[0])

    exp = np.zeros((len(labels_unique), len(labels_unique)))
    for i, c1 in enumerate(labels_unique):
        for j, c2 in enumerate(labels_unique):
            source_factor = np.sum(degrees[labels == c1])
            target_factor = np.sum(degrees[labels == c2])

            exp[i, j] = target_factor
            exp[i, j] /= np.sum(degrees)
            if c1 == c2:
                if symmetric:
                    exp[i, j] /= 2
                elif only_inter:
                    exp[i, j] = np.nan
            if symmetric:
                exp[i, j] *= source_factor

    exp = pd.DataFrame(exp, columns=labels_unique, index=labels_unique)
    return exp


def _observed_permuted(adj, labels, observed, symmetric=True, batch_size=1):
    results = []
    for _ in range(batch_size):
        # Permute labels
        curr_labels = labels.sample(frac=1).reset_index(drop=True)
        permuted = _observed_n_clusters_links(adj, curr_labels, symmetric=symmetric)
        counts_pos = permuted.values[observed.values > 0] < observed.values[observed.values > 0]
        counts_neg = permuted.values[observed.values < 0] > observed.values[observed.values < 0]
        results.append((permuted, counts_pos, counts_neg))
    return results


def _generate_sample_permutations(samples1, samples2, n_perms):
    """Generator function to yield sample permutations one at a time."""
    all_samples = np.concatenate((samples1, samples2))
    n_samples1 = len(samples1)

    for _ in range(n_perms):
        # Generate one permutation at a time
        perm = np.random.permutation(all_samples)
        yield perm[:n_samples1]


def _observed_expected_diff_enrichment(enrichments, condition1, condition2):
    observed = enrichments[condition1] - enrichments[condition2]
    return observed.loc[enrichments[condition1].index, enrichments[condition1].columns]


def _nhood_enrichment(
    adj,
    labels,
    log_fold_change: bool = False,
    only_inter: bool = True,
    symmetric: bool = False,
    pvalues: bool = False,
    n_perms: int = 1000,
    n_jobs: int = 1,
    batch_size: int = 10,
    observed_expected=False,
):
    if only_inter:
        adj = _remove_intra_cluster_links(labels, adj)

    cluster_categories = labels.cat.categories

    observed = _observed_n_clusters_links(
        adj,
        labels=labels,
        symmetric=symmetric,
    )

    if not pvalues:
        expected = _expected_n_clusters_links(
            adj,
            labels=labels,
            only_inter=only_inter,
            symmetric=symmetric,
        )
    else:
        counts = np.zeros_like(observed.values)
        expected = np.zeros_like(observed.values)

        if n_jobs == 1:
            with tqdm(total=n_perms) as pbar:
                for _ in range(n_perms):
                    results = _observed_permuted(adj, labels=labels, observed=observed, symmetric=symmetric)
                    for permuted, counts_pos, counts_neg in results:
                        expected += permuted
                        counts[observed.values > 0] += counts_pos
                        counts[observed.values < 0] += counts_neg
                        pbar.update(1)
        else:
            n_batches = (n_perms + batch_size - 1) // batch_size

            worker = partial(
                _observed_permuted, adj, labels=labels, observed=observed, symmetric=symmetric, batch_size=batch_size
            )
            with ProcessPoolExecutor(max_workers=n_jobs) as executor:
                with tqdm(total=n_perms) as pbar:
                    futures = [executor.submit(worker) for _ in range(n_batches)]

                    for future in as_completed(futures):
                        batch_results = future.result()
                        for permuted, counts_pos, counts_neg in batch_results:
                            expected += permuted
                            counts[observed.values > 0] += counts_pos
                            counts[observed.values < 0] += counts_neg
                            pbar.update(1)
                            if pbar.n >= n_perms:  # Ensure we don't exceed n_perms
                                break

        expected /= n_perms
        expected = pd.DataFrame(expected, columns=cluster_categories, index=cluster_categories)

        emprical_pvalues = pd.DataFrame(1 - (counts / n_perms), columns=observed.columns, index=observed.index)

    enrichment = np.log2(observed / expected) if log_fold_change else observed - expected
    if only_inter:
        np.fill_diagonal(observed.values, np.nan)
        np.fill_diagonal(expected.values, np.nan)
        np.fill_diagonal(enrichment.values, np.nan)

    result = {"enrichment": enrichment}

    if pvalues:
        result["pvalue"] = emprical_pvalues

    if observed_expected:
        result["observed"] = observed
        result["expected"] = expected
    return result


@d.dedent
def nhood_enrichment(
    adata: AnnData,
    cluster_key: str,
    connectivity_key: str | None = None,
    log_fold_change: bool = False,
    only_inter: bool = True,
    symmetric: bool = False,
    pvalues: bool = False,
    n_perms: int = 1000,
    n_jobs: int = 1,
    batch_size: int = 10,
    observed_expected: bool = False,
    copy: bool = False,
) -> dict | None:
    """
    A modified version of squidpy's `neighborhood enrichment <https://squidpy.readthedocs.io/en/stable/api/squidpy.gr.nhood_enrichment.html>`_.

    This function computes the neighborhood enrichment between clusters in the spatial graph.
    It allows for the computation of the expected neighborhood enrichment using the analytical formula or by permutation.
    The analytical version is much faster, but the version based on permutation allows to estimate p-values for each enrichment value.

    Setting the symmetric parameter to `False` allows to compute the neighborhood enrichment between `cell1` and `cell2` as the ratio between the number of links between `cell1` and `cell2` and the total number of links of `cell1`.
    This results in enrichment values that are not symmetric, i.e. the neighborhood enrichment between `cell1` and `cell2` is not equal to the enrichment between `cell2` and `cell1`.

    Parameters
    ----------
    %(adata)s
    %(cluster_key)s
    %(conn_key)s
    only_inter
        Consider only links between cells that belong to the different clusters.
    symmetric
        If `True`, the neighborhood enrichment between `cell1` and `cell2` is equal to the enrichment between `cell2` and `cell1`.
    pvalues
        If `True`, compute the p-values for each neighborhood enrichment value using permutation of the cluster labels.
    n_perms
        Number of permutations to use to compute the expected neighborhood enrichment if `pvalues` is `True`.
    n_jobs
        Number of jobs to run in parallel if `pvalues` is `True`.
    batch_size
        Number of permutations to run in each batch if `pvalues` is `True`.
    %(copy)s
    observed_expected
        If `True`, return the observed and expected neighborhood proportions.

    Returns
    -------
    If ``copy = True``, returns a :class:`dict` with the following keys:
        - ``'enrichment'`` - the neighborhood enrichment.
        - ``'pvalue'`` - the enrichment pvalues (if `pvalues` is `True`).
        - ``'observed'`` - the observed neighborhood proportions (if `observed_expected is True`).
        - ``'expected'`` - the expected neighborhood proportions (if `observed_expected is True`).

    Otherwise, modifies the ``adata`` with the following key:
        - :attr:`anndata.AnnData.uns` ``['{cluster_key}_nhood_enrichment']`` - the above mentioned dict.
        - :attr:`anndata.AnnData.uns` ``['{cluster_key}_nhood_enrichment']['params']`` - the parameters used.
    """
    connectivity_key = Key.obsp.spatial_conn(connectivity_key)
    _assert_connectivity_key(adata, connectivity_key)
    _assert_categorical_obs(adata, key=cluster_key)

    result = _nhood_enrichment(
        adata.obsp[connectivity_key],
        adata.obs[cluster_key],
        log_fold_change=log_fold_change,
        only_inter=only_inter,
        symmetric=symmetric,
        pvalues=pvalues,
        n_perms=n_perms,
        n_jobs=n_jobs,
        batch_size=batch_size,
        observed_expected=observed_expected,
    )

    if copy:
        return result
    else:
        adata.uns[f"{cluster_key}_nhood_enrichment"] = result
        adata.uns[f"{cluster_key}_nhood_enrichment"]["params"] = {
            "connectivity_key": connectivity_key,
            "log_fold_change": log_fold_change,
            "only_inter": only_inter,
            "symmetric": symmetric,
            "pvalues": pvalues,
            "n_perms": n_perms if pvalues else None,
        }


def _diff_nhood_enrichment(
    labels: pd.Categorical,
    conditions: pd.Categorical,
    condition_groups: tuple[str, str],
    connectivities: sp.csr_matrix,
    pvalues: bool = False,
    libraries: pd.Categorical | None = None,
    n_perms: int = 1000,
    n_jobs: int = 1,
    **nhood_kwargs,
):
    enrichments = {}
    for condition in condition_groups:
        condition_mask = conditions == condition

        labels_condition = labels[condition_mask]
        labels_condition = labels_condition.cat.set_categories(labels.cat.categories)

        connectivities_condition = connectivities[condition_mask, :][:, condition_mask]

        enrichments[condition] = _nhood_enrichment(connectivities_condition, labels_condition, **nhood_kwargs)[
            "enrichment"
        ]

    result = {}
    condition_pairs = combinations(condition_groups, 2)

    for condition1, condition2 in condition_pairs:
        observed_diff_enrichment = _observed_expected_diff_enrichment(enrichments, condition1, condition2)
        result_key = f"{condition1}_{condition2}"
        result[result_key] = {"enrichment": observed_diff_enrichment}

        if pvalues:
            result[result_key]["pvalue_counts"] = np.zeros_like(observed_diff_enrichment.values)

            samples1 = libraries[conditions == condition1].unique()
            samples2 = libraries[conditions == condition2].unique()

            sample_perm_generator = _generate_sample_permutations(samples1, samples2, n_perms)

            if n_jobs == 1:
                with tqdm(total=n_perms) as pbar:
                    for samples_condition1_permuted in sample_perm_generator:
                        condition_permuted = pd.Categorical(libraries.isin(samples_condition1_permuted).astype(int))
                        expected_diff_enrichment = _diff_nhood_enrichment(
                            labels, condition_permuted, [0, 1], libraries, connectivities, pvalues=False, **nhood_kwargs
                        )["0_1"]["enrichment"]

                        counts_pos = (
                            expected_diff_enrichment.values[observed_diff_enrichment.values > 0]
                            < observed_diff_enrichment.values[observed_diff_enrichment.values > 0]
                        )
                        counts_neg = (
                            expected_diff_enrichment.values[observed_diff_enrichment.values < 0]
                            > observed_diff_enrichment.values[observed_diff_enrichment.values < 0]
                        )

                        result[result_key]["pvalue_counts"][observed_diff_enrichment.values > 0] += counts_pos
                        result[result_key]["pvalue_counts"][observed_diff_enrichment.values < 0] += counts_neg
                        pbar.update(1)
            else:
                worker = partial(
                    _diff_nhood_enrichment,
                    labels=labels,
                    condition_groups=[0, 1],
                    libraries=libraries,
                    connectivities=connectivities,
                    pvalues=False,
                    **nhood_kwargs,
                )
                with ProcessPoolExecutor(max_workers=n_jobs) as executor:
                    with tqdm(total=n_perms) as pbar:
                        futures = []
                        for _ in range(n_perms):
                            condition_permuted = pd.Categorical(libraries.isin(next(sample_perm_generator)).astype(int))
                            futures.append(executor.submit(worker, conditions=condition_permuted))

                        for future in as_completed(futures):
                            future_result = future.result()
                            expected_diff_enrichment = future_result["0_1"]["enrichment"]

                            counts_pos = (
                                expected_diff_enrichment.values[observed_diff_enrichment.values > 0]
                                < observed_diff_enrichment.values[observed_diff_enrichment.values > 0]
                            )
                            counts_neg = (
                                expected_diff_enrichment.values[observed_diff_enrichment.values < 0]
                                > observed_diff_enrichment.values[observed_diff_enrichment.values < 0]
                            )

                            result[result_key]["pvalue_counts"][observed_diff_enrichment.values > 0] += counts_pos
                            result[result_key]["pvalue_counts"][observed_diff_enrichment.values < 0] += counts_neg
                            pbar.update(1)
    return result


@d.dedent
def diff_nhood_enrichment(
    adata: AnnData,
    cluster_key: str,
    condition_key: str,
    condition_groups: tuple[str, str] | None = None,
    connectivity_key: str | None = None,
    pvalues: bool = False,
    library_key: str | None = "library_id",
    n_perms: int = 1000,
    n_jobs: int | None = None,
    copy: bool = False,
    **nhood_kwargs,
) -> dict | None:
    r"""
    Differential neighborhood enrichment between conditions.

    Parameters
    ----------
    %(adata)s
    %(cluster_key)s

    condition_key
        Key in :attr:`anndata.AnnData.obs` where the sample condition is stored.
    condition_groups
        The condition groups to compare. If `None`, all conditions in `condition_key` will be used.
    %(conn_key)s
    pvalues
        If `True`, compute the p-values for each differential neighborhood enrichment through permutation of the condition key for each Z-dimension.
    library_key
        If multiple library_id, column in anndata.AnnData.obs which stores mapping between library_id and obs. Used only if `pvalues` is `True` to permute the condition labels.
    n_perms
        Number of permutations to use to compute the expected neighborhood enrichment if `pvalues` is `True`.
    n_jobs
        Number of jobs to run in parallel if `pvalues` is `True`. `-1` means using all processors.

    %(copy)s
    nhood_kwargs
        Keyword arguments for :func:`gr.nhood_enrichment`. The following arguments are not allowed:
            - ``n_perms``
            - ``pvalues``
            - ``n_jobs``

    Returns
    -------
    If ``copy = True``, returns a :class:`dict` of all pairwise differential neighborhood enrichments between conditions stored as ``{condition1}_{condition2}``.
    The differential neighborhood enrichment is a :class:`dict` with the following keys:
        - ``'enrichment'`` - the differential neighborhood enrichment.
        - ``'pvalue'`` - the enrichment pvalues (if `pvalues` is `True`).

    """
    connectivity_key = Key.obsp.spatial_conn(connectivity_key)
    _assert_connectivity_key(adata, connectivity_key)
    _assert_categorical_obs(adata, key=cluster_key)
    _assert_categorical_obs(adata, key=condition_key)

    if condition_groups is None:
        condition_groups = adata.obs[condition_key].cat.categories

    if "observed_expected" in nhood_kwargs:
        warnings.warn(
            "The `observed_expected` can be used only in `pl.nhood_enrichment`, hence it will be ignored.", stacklevel=2
        )

    diff_nhood = _diff_nhood_enrichment(
        labels=adata.obs[cluster_key],
        conditions=adata.obs[condition_key],
        condition_groups=condition_groups,
        connectivities=adata.obsp[connectivity_key],
        pvalues=pvalues,
        libraries=adata.obs[library_key] if pvalues else None,
        n_perms=n_perms,
        n_jobs=n_jobs,
        **nhood_kwargs,
    )

    result = {}
    for condition_pair_key in diff_nhood.keys():
        result[condition_pair_key] = {}
        result[condition_pair_key]["enrichment"] = diff_nhood[condition_pair_key]["enrichment"]
        if pvalues:
            result[condition_pair_key]["pvalue"] = pd.DataFrame(
                1 - (diff_nhood[condition_pair_key]["pvalue_counts"] / n_perms),
                columns=diff_nhood[condition_pair_key]["enrichment"].columns,
                index=diff_nhood[condition_pair_key]["enrichment"].index,
            )

    if copy:
        return result
    else:
        adata.uns[f"{cluster_key}_{condition_key}_diff_nhood_enrichment"] = result
        
        

import warnings
from itertools import combinations
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anndata import AnnData
from matplotlib import rcParams
from matplotlib.axes import Axes
from squidpy._docs import d
from squidpy.gr._utils import _assert_categorical_obs
from squidpy.pl._color_utils import Palette_t, _maybe_set_colors
from squidpy.pl._graph import _get_data
from squidpy.pl._spatial_utils import _panel_grid

from copy import copy
from types import MappingProxyType
from typing import Any, Mapping

import matplotlib as mpl
import numpy as np
import seaborn as sns
import squidpy as sq
from anndata import AnnData
from matplotlib import colors as mcolors
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import PathPatch
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.cluster import hierarchy as sch
from squidpy._constants._pkg_constants import Key

try:
    from matplotlib import colormaps as cm
except ImportError:
    from matplotlib import cm
    

def _get_cmap_norm(
    adata: AnnData,
    key: str,
    order: tuple[list[int], list[int]] | None | None = None,
) -> tuple[mcolors.ListedColormap, mcolors.ListedColormap, mcolors.BoundaryNorm, mcolors.BoundaryNorm, int]:
    n_rows = n_cols = adata.obs[key].nunique()

    colors = adata.uns[Key.uns.colors(key)]

    if order is not None:
        row_order, col_order = order
        row_colors = [colors[i] for i in row_order]
        col_colors = [colors[i] for i in col_order]

        n_rows = len(row_order)
        n_cols = len(col_order)
    else:
        row_colors = col_colors = colors

    row_cmap = mcolors.ListedColormap(row_colors)
    col_cmap = mcolors.ListedColormap(col_colors)
    row_norm = mcolors.BoundaryNorm(np.arange(n_rows + 1), row_cmap.N)
    col_norm = mcolors.BoundaryNorm(np.arange(n_cols + 1), col_cmap.N)

    return row_cmap, col_cmap, row_norm, col_norm, n_rows

def _heatmap(
    adata: AnnData,
    key: str,
    rows: list[str] | None = None,
    cols: list[str] | None = None,
    title: str = "",
    method: str | None = None,
    cont_cmap: str | mcolors.Colormap = "bwr",
    annotate: bool = True,
    fontsize: int | None = None,
    figsize: tuple[float, float] | None = None,
    dpi: int | None = None,
    cbar_kwargs: Mapping[str, Any] = MappingProxyType({}),
    ax: Axes | None = None,
    n_digits: int = 2,
    show_cols: bool = True,
    show_rows: bool = True,
    **kwargs: Any,
) -> mpl.figure.Figure:
    cbar_kwargs = dict(cbar_kwargs)

    if fontsize is not None:
        kwargs["annot_kws"] = {"fontdict": {"fontsize": fontsize}}

    if ax is None:
        fig, ax = plt.subplots(constrained_layout=True, dpi=dpi, figsize=figsize)
    else:
        fig = ax.figure

    if method is not None:
        row_order, col_order, row_link, col_link = sq.pl._utils._dendrogram(
            adata.X, method, optimal_ordering=adata.n_obs <= 1500
        )
    else:
        row_order = (
            np.arange(len(adata.obs[key]))
            if rows is None
            else np.argwhere(adata.obs.index.isin(np.array(rows).astype(str))).flatten()
        )
        col_order = (
            np.arange(len(adata.var_names))
            if cols is None
            else np.argwhere(adata.var_names.isin(np.array(cols).astype(str))).flatten()
        )

    row_order = row_order[::-1]
    row_labels = adata.obs[key].iloc[row_order]
    col_labels = adata.var_names[col_order]

    data = adata[row_order, col_order].copy().X

    # row_cmap, col_cmap, row_norm, col_norm, n_cls = sq.pl._utils._get_cmap_norm(adata, key, order=(row_order, len(row_order) + col_order))
    row_cmap, col_cmap, row_norm, col_norm, n_cls = _get_cmap_norm(adata, key, order=(row_order, col_order))
    col_norm = mcolors.BoundaryNorm(np.arange(len(col_order) + 1), col_cmap.N)

    row_sm = mpl.cm.ScalarMappable(cmap=row_cmap, norm=row_norm)
    col_sm = mpl.cm.ScalarMappable(cmap=col_cmap, norm=col_norm)

    vmin = kwargs.pop("vmin", np.nanmin(data))
    vmax = kwargs.pop("vmax", np.nanmax(data))
    vcenter = kwargs.pop("vcenter", 0)
    norm = mpl.colors.TwoSlopeNorm(vcenter=vcenter, vmin=vmin, vmax=vmax)
    cont_cmap = copy(cm.get_cmap(cont_cmap))
    cont_cmap.set_bad(color="grey")

    annot = np.round(data[::-1], n_digits).astype(str) if annotate else None
    if "significant" in adata.layers:
        significant = adata.layers["significant"].astype(str)
        annot = np.char.add(np.empty_like(data[::-1], dtype=str), significant[row_order[:, None], col_order][::-1])

    ax = sns.heatmap(
        data[::-1],
        cmap=cont_cmap,
        norm=norm,
        ax=ax,
        square=True,
        annot=annot,
        cbar=False,
        fmt="",
        **kwargs,
    )

    for _, spine in ax.spines.items():
        spine.set_visible(True)

    ax.tick_params(top=False, bottom=False, labeltop=False, labelbottom=False)
    ax.set_xticks([])
    ax.set_yticks([])

    divider = make_axes_locatable(ax)
    row_cats = divider.append_axes("left", size=0.1, pad=0.1)
    col_cats = divider.append_axes("bottom", size=0.1, pad=0.1)
    cax = divider.append_axes("right", size="2%", pad=0.1)

    if method is not None:  # cluster rows but don't plot dendrogram
        col_ax = divider.append_axes("top", size="5%")
        sch.dendrogram(col_link, no_labels=True, ax=col_ax, color_threshold=0, above_threshold_color="black")
        col_ax.axis("off")

    c = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cont_cmap),
        cax=cax,
        ticks=np.linspace(norm.vmin, norm.vmax, 10),
        orientation="vertical",
        format="%0.2f",
        **cbar_kwargs,
    )
    c.ax.tick_params(labelsize=fontsize)

    # column labels colorbar
    c = fig.colorbar(col_sm, cax=col_cats, orientation="horizontal", ticklocation="bottom")

    if rows == cols or show_cols is False:
        c.set_ticks([])
        c.set_ticklabels([])
    else:
        c.set_ticks(np.arange(len(col_labels)) + 0.5)
        c.set_ticklabels(col_labels, fontdict={"fontsize": fontsize})
        if np.any([len(l) > 3 for l in col_labels]):
            c.ax.tick_params(rotation=90)
    c.outline.set_visible(False)

    # row labels colorbar
    c = fig.colorbar(row_sm, cax=row_cats, orientation="vertical", ticklocation="left")
    if show_rows is False:
        c.set_ticks([])
        c.set_ticklabels([])
    else:
        c.set_ticks(np.arange(n_cls) + 0.5)
        c.set_ticklabels(row_labels, fontdict={"fontsize": fontsize})
        c.set_label(key, fontsize=fontsize)
    c.outline.set_visible(False)

    ax.set_title(title, fontdict={"fontsize": fontsize})

    return fig, ax


def _plot_nhood_enrichment(
    adata: AnnData,
    nhood_enrichment_values: dict,
    cluster_key: str,
    row_groups: str | None = None,
    col_groups: str | None = None,
    annotate: bool = False,
    n_digits: int = 2,
    significance: float | None = None,
    method: str | None = None,
    title: str | None = "Neighborhood enrichment",
    cmap: str = "bwr",
    palette: Palette_t = None,
    cbar_kwargs: Mapping[str, Any] = MappingProxyType({}),
    fontsize=None,
    figsize: tuple[float, float] | None = None,
    dpi: int | None = None,
    ax: Axes | None = None,
    **kwargs: Any,
):
    enrichment = nhood_enrichment_values["enrichment"]
    adata_enrichment = AnnData(X=enrichment.astype(np.float32))
    adata_enrichment.obs[cluster_key] = pd.Categorical(enrichment.index)

    if significance is not None:
        if "pvalue" not in nhood_enrichment_values:
            warnings.warn(
                "Significance requires gr.nhood_enrichment to be run with pvalues=True. Ignoring significance.",
                UserWarning,
                stacklevel=2,
            )
        else:
            adata_enrichment.layers["significant"] = np.empty_like(enrichment, dtype=str)
            adata_enrichment.layers["significant"][nhood_enrichment_values["pvalue"].values <= significance] = "*"

    _maybe_set_colors(source=adata, target=adata_enrichment, key=cluster_key, palette=palette)

    if figsize is None:
        figsize = list(adata_enrichment.shape[::-1])

        if row_groups is not None:
            figsize[1] = len(row_groups)

        if col_groups is not None:
            figsize[0] = len(col_groups)

        figsize = tuple(figsize)

    _heatmap(
        adata_enrichment,
        key=cluster_key,
        rows=row_groups,
        cols=col_groups,
        annotate=annotate,
        n_digits=n_digits,
        method=method,
        title=title,
        cont_cmap=cmap,
        fontsize=fontsize,
        figsize=figsize,
        dpi=dpi,
        cbar_kwargs=cbar_kwargs,
        ax=ax,
        **kwargs,
    )


@d.dedent
def plt_diff_nhood_enrichment(
    adata: AnnData,
    cluster_key: str,
    condition_key: str,
    condition_groups: list[str] | None = None,
    hspace: float = 0.25,
    wspace: float | None = None,
    ncols: int = 1,
    **nhood_kwargs: Any,
) -> None:
    r"""
    Plot the difference in neighborhood enrichment between conditions.

    The difference is computed by :func:`cellcharter.gr.diff_nhood_enrichment`.

    Parameters
    ----------
    %(adata)s
    %(cluster_key)s
    condition_key
        Key in ``adata.obs`` that stores the sample condition (e.g., normal vs disease).
    condition_groups
        Restrict the conditions to these clusters. If `None`, all groups are plotted.
    hspace
        Height space between panels.
    wspace
        Width space between panels.
    ncols
        Number of panels per row.
    nhood_kwargs
        Keyword arguments for :func:`cellcharter.pl.nhood_enrichment`.

    Returns
    -------
    %(plotting_returns)s
    """
    _assert_categorical_obs(adata, key=cluster_key)
    _assert_categorical_obs(adata, key=condition_key)

    conditions = adata.obs[condition_key].cat.categories if condition_groups is None else condition_groups

    if nhood_kwargs is None:
        nhood_kwargs = {}

    cmap = nhood_kwargs.pop("cmap", "PRGn_r")
    save = nhood_kwargs.pop("save", None)

    n_combinations = len(conditions) * (len(conditions) - 1) // 2

    figsize = nhood_kwargs.get("figsize", rcParams["figure.figsize"])

    # Plot neighborhood enrichment for each condition pair as a subplot
    _, grid = _panel_grid(
        num_panels=n_combinations,
        hspace=hspace,
        wspace=0.75 / figsize[0] + 0.02 if wspace is None else wspace,
        ncols=ncols,
        dpi=nhood_kwargs.get("dpi", rcParams["figure.dpi"]),
        figsize=nhood_kwargs.get("dpi", figsize),
    )

    axs = [plt.subplot(grid[c]) for c in range(n_combinations)]

    for i, (condition1, condition2) in enumerate(combinations(conditions, 2)):
        if f"{condition1}_{condition2}" not in adata.uns[f"{cluster_key}_{condition_key}_diff_nhood_enrichment"]:
            nhood_enrichment_values = dict(
                adata.uns[f"{cluster_key}_{condition_key}_diff_nhood_enrichment"][f"{condition2}_{condition1}"]
            )
            nhood_enrichment_values["enrichment"] = -nhood_enrichment_values["enrichment"]
        else:
            nhood_enrichment_values = adata.uns[f"{cluster_key}_{condition_key}_diff_nhood_enrichment"][
                f"{condition1}_{condition2}"
            ]

        _plot_nhood_enrichment(
            adata,
            nhood_enrichment_values,
            cluster_key,
            cmap=cmap,
            ax=axs[i],
            title=f"{condition1} vs {condition2}",
            show_cols=i >= n_combinations - ncols,  # Show column labels only the last subplot of each grid column
            show_rows=i % ncols == 0,  # Show row labels only for the first subplot of each grid row
            **nhood_kwargs,
        )

    if save is not None:
        plt.savefig(save, bbox_inches="tight")
        

@d.dedent
def plt_nhood_enrichment(
    adata: AnnData,
    cluster_key: str,
    row_groups: list[str] | None = None,
    col_groups: list[str] | None = None,
    min_freq: float | None = None,
    annotate: bool = False,
    transpose: bool = False,
    method: str | None = None,
    title: str | None = "Neighborhood enrichment",
    cmap: str = "bwr",
    palette: Palette_t = None,
    cbar_kwargs: Mapping[str, Any] = MappingProxyType({}),
    figsize: tuple[float, float] | None = None,
    dpi: int | None = None,
    ax: Axes | None = None,
    n_digits: int = 2,
    significance: float | None = None,
    save: str | Path | None = None,
    **kwargs: Any,
) -> None:
    """
    A modified version of squidpy's function for `plotting neighborhood enrichment <https://squidpy.readthedocs.io/en/stable/api/squidpy.pl.nhood_enrichment.html>`_.

    The enrichment is computed by :func:`cellcharter.gr.nhood_enrichment`.

    Parameters
    ----------
    %(adata)s
    %(cluster_key)s
    row_groups
        Restrict the rows to these groups. If `None`, all groups are plotted.
    col_groups
        Restrict the columns to these groups. If `None`, all groups are plotted.
    %(heatmap_plotting)s

    n_digits
        The number of digits of the number in the annotations.
    significance
        Mark the values that are below this threshold with a star. If `None`, no significance is computed. It requires ``gr.nhood_enrichment`` to be run with ``pvalues=True``.
    kwargs
        Keyword arguments for :func:`matplotlib.pyplot.text`.

    Returns
    -------
    %(plotting_returns)s
    """
    _assert_categorical_obs(adata, key=cluster_key)
    nhood_enrichment_values = _get_data(adata, cluster_key=cluster_key, func_name="nhood_enrichment").copy()
    nhood_enrichment_values["enrichment"][np.isinf(nhood_enrichment_values["enrichment"])] = np.nan

    if transpose:
        nhood_enrichment_values["enrichment"] = nhood_enrichment_values["enrichment"].T

    if min_freq is not None:
        frequency = adata.obs[cluster_key].value_counts(normalize=True)
        nhood_enrichment_values["enrichment"].loc[frequency[frequency < min_freq].index] = np.nan
        nhood_enrichment_values["enrichment"].loc[:, frequency[frequency < min_freq].index] = np.nan

    _plot_nhood_enrichment(
        adata,
        nhood_enrichment_values,
        cluster_key,
        row_groups=row_groups,
        col_groups=col_groups,
        annotate=annotate,
        method=method,
        title=title,
        cmap=cmap,
        palette=palette,
        cbar_kwargs=cbar_kwargs,
        figsize=figsize,
        dpi=dpi,
        ax=ax,
        n_digits=n_digits,
        significance=significance,
        **kwargs,
    )

    if save is not None:
        plt.savefig(save, bbox_inches="tight")
