"""Overcorrection and clustering helpers for integration scoring."""
import warnings

import numpy as np
import scanpy as sc
from scipy import sparse
from sklearn.neighbors import NearestNeighbors


def overcorrection_score(emb, celltype, n_neighbors=100, n_samples=None, min_cells_per_type=5, random_state=42, weighted=False):
    """
    Improved overcorrection score that evaluates whether integration has over-mixed
    biological cell types while removing batch effects.

    Parameters:
    -----------
    emb : array-like, shape (n_cells, n_features)
        Embedding coordinates (e.g., UMAP, PCA)
    celltype : array-like, shape (n_cells,)
        Cell type labels for each cell
    n_neighbors : int, optional (default=30)
        Number of neighbors to consider for each cell
    n_samples : int, optional (default=1000)
        Number of cells to sample for estimation (use None for all cells)
    min_cells_per_type : int, optional (default=5)
        Minimum number of cells required for a cell type to be included in scoring
    random_state : int, optional (default=42)
        Random seed for reproducibility
    weighted : bool, optional (default=True)
        Whether to weight scores by cell type prevalence

    Returns:
    --------
    score : float
        Overcorrection score (higher values indicate more overcorrection)
    celltype_scores : dict
        Dictionary with scores for each cell type
    """

    # Input validation
    if len(emb) != len(celltype):
        raise ValueError("emb and celltype must have the same length")

    if n_neighbors >= len(emb):
        warnings.warn(f"n_neighbors ({n_neighbors}) is too large for dataset size ({len(emb)}). Reducing to {len(emb) - 1}")
        n_neighbors = len(emb) - 1

    # Convert to numpy arrays
    emb = np.asarray(emb)
    celltype = np.asarray(celltype)

    # Get unique cell types and their counts
    unique_types, type_counts = np.unique(celltype, return_counts=True)

    # Filter out cell types with too few cells
    valid_types = unique_types[type_counts >= min_cells_per_type]
    if len(valid_types) < 2:
        raise ValueError(f"Need at least 2 cell types with ≥ {min_cells_per_type} cells each")

    # Create a mask for valid cells
    valid_mask = np.isin(celltype, valid_types)

    if not np.all(valid_mask):
        warnings.warn(f"Ignoring {np.sum(~valid_mask)} cells from rare cell types (< {min_cells_per_type} cells)")

    # Subset to valid cells
    emb_valid = emb[valid_mask]
    celltype_valid = celltype[valid_mask]

    # Build nearest neighbors graph
    nne = NearestNeighbors(n_neighbors=min(n_neighbors + 1, len(emb_valid)), n_jobs=-1)  # Use all available cores
    nne.fit(emb_valid)
    kmatrix = nne.kneighbors_graph(emb_valid, mode="connectivity")

    # Remove self-connections
    kmatrix = kmatrix - sparse.identity(kmatrix.shape[0])

    if n_samples is not None and n_samples < len(emb_valid):
        rng = np.random.RandomState(random_state)

    # Calculate scores per cell type
    celltype_scores = {}
    for ct in valid_types:
        # Get indices of cells of this type
        ct_indices = np.where(celltype_valid == ct)[0]

        # Sample from this cell type if needed
        if n_samples is not None:
            n_sample_ct = max(1, int(n_samples * len(ct_indices) / len(emb_valid)))
            if n_sample_ct < len(ct_indices):
                ct_sample_indices = rng.choice(ct_indices, size=n_sample_ct, replace=False)
            else:
                ct_sample_indices = ct_indices
        else:
            ct_sample_indices = ct_indices

        # Calculate average same-type proportion for this cell type
        same_type_props = []
        for i in ct_sample_indices:
            # Get neighbors (excluding self)
            neighbors = kmatrix[i].nonzero()[1]

            # Calculate proportion of same-type neighbors
            same_type_count = np.sum(celltype_valid[neighbors] == celltype_valid[i])
            same_type_prop = same_type_count / len(neighbors) if len(neighbors) > 0 else 0
            same_type_props.append(same_type_prop)

        celltype_scores[ct] = np.mean(same_type_props) if same_type_props else 0

    # Calculate overall score
    if weighted:
        # Weight by cell type prevalence
        weights = [type_counts[unique_types == ct][0] for ct in valid_types]
        overall_score = 1 - np.average(list(celltype_scores.values()), weights=weights)
    else:
        # Simple average across cell types
        overall_score = 1 - np.mean(list(celltype_scores.values()))

    return overall_score


def getNClusters(
    adata,
    n_cluster,
    range_min=0,
    range_max=3,
    max_steps=20,
    method="louvain",
    random_state=42,
    neighbors_key=None,
    key_added=None,
    use_rapids=False,
):
    """Binary search for Louvain/Leiden resolution yielding target n_clusters."""
    # optional rapids_singlecell backend (2026-08-24); rsc.tl.louvain takes no random_state
    if use_rapids:
        import rapids_singlecell as rsc

        cluster_fn = {"louvain": rsc.tl.louvain, "leiden": rsc.tl.leiden}
    else:
        cluster_fn = {"louvain": sc.tl.louvain, "leiden": sc.tl.leiden}
    if method not in cluster_fn:
        raise ValueError(f"Unknown method: {method}. Use 'louvain' or 'leiden'.")

    this_min, this_max = float(range_min), float(range_max)
    for _ in range(max_steps):
        res = (this_min + this_max) / 2
        key = method if key_added is None else key_added
        kwargs = dict(resolution=res, key_added=key, neighbors_key=neighbors_key)
        if not (use_rapids and method == "louvain"):
            kwargs["random_state"] = random_state
        cluster_fn[method](adata, **kwargs)
        n = adata.obs[key].nunique()
        if n > n_cluster:
            this_max = res
        elif n < n_cluster:
            this_min = res
        else:
            return res
    return res
