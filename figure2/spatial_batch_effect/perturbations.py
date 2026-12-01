"""perturbations.py - Geometric perturbations for the spatial_batch_effect task.

Contents:
  - split_slice: split a 3D volume into N z-slabs (equal cell count)
  - tps_deformation: thin-plate-spline deformation of a slice's coordinates
    (scipy-only inline implementation; the external `tps` package exists only in
    the tiscope env, but this module is imported from the nichecompass env too)
  - align_bboxes: rigid translation aligning the query slice's bounding-box min
    corner to the reference's (heart sections ship in translated frames,
    2026-11-23)
  - crop_slices: crop two slices along an axis so they overlap only in the
    middle; overlay_ratio controls the shared fraction (1.0 => no crop)

Rotation was dropped on 2026-11-23: TISCOPE and NicheCompass each build their
spatial kNN graph per slice and never compare coordinates across slices, so a
rigid rotation (which preserves within-slice distances) could not affect any
metric - it only re-oriented spatial figures.
"""

import numpy as np
from scipy.spatial.distance import cdist


def split_slice(adata, spatial_key, split_num=5, axis=2):
    """Split adata into split_num slabs along the given axis, equal cell count."""
    spatial_points = adata.obsm[spatial_key]
    N = spatial_points.shape[0]
    sorted_points = np.argsort(spatial_points[:, axis])
    points_per_segment = len(sorted_points) // split_num
    split_adata = []
    for slice_id, i in enumerate(range(0, N, points_per_segment)):
        sorted_adata = adata[sorted_points[i : i + points_per_segment], :].copy()
        sorted_adata.obs["slice"] = slice_id
        split_adata.append(sorted_adata)
    return split_adata[:split_num]


class _PolynomialFeatures:
    def __init__(self, degree=1):
        self.degree = degree

    def fit(self, X):
        return self

    def transform(self, X):
        ones = np.ones((X.shape[0], 1), dtype=X.dtype)
        return np.hstack([ones, X])


class _ThinPlateSpline:
    def __init__(self, alpha=0.0):
        self.alpha = alpha
        self.parameters = None
        self.control_points = None
        self._pf = _PolynomialFeatures(1)

    def fit(self, X, Y):
        self.control_points = np.atleast_2d(X)
        Y = np.atleast_2d(Y)
        n = self.control_points.shape[0]
        dist = cdist(self.control_points, self.control_points).astype(X.dtype)
        dist[dist == 0] = 1
        phi = dist**2 * np.log(dist)
        X_p = self._pf.transform(self.control_points)
        A = np.vstack([
            np.hstack([phi + self.alpha * np.eye(n, dtype=X.dtype), X_p]),
            np.hstack([X_p.T, np.zeros((X_p.shape[1], X_p.shape[1]), dtype=X.dtype)]),
        ])
        B = np.vstack([Y, np.zeros((X_p.shape[1], Y.shape[1]), dtype=X.dtype)])
        self.parameters = np.linalg.solve(A, B)
        return self

    def transform(self, X):
        X = np.atleast_2d(X)
        dist = cdist(X, self.control_points).astype(X.dtype)
        dist[dist == 0] = 1
        phi = dist**2 * np.log(dist)
        X_p = self._pf.transform(X)
        return np.hstack([phi, X_p]) @ self.parameters


def tps_deformation(adata, spatial_key, key_added, grid_num=2, tps_noise_scale=25,
                    alpha=0.1):
    """Deform a slice's coords with a TPS fitted on a jittered control grid."""
    spatial = adata.obsm[spatial_key]
    x_min, x_max = np.min(spatial[:, 0]), np.max(spatial[:, 0])
    y_min, y_max = np.min(spatial[:, 1]), np.max(spatial[:, 1])

    grid_size_x = (x_max - x_min) / grid_num
    grid_size_y = (y_max - y_min) / grid_num
    x_grid = np.linspace(x_min, x_max, grid_num + 1)[:-1] + grid_size_x / 2
    y_grid = np.linspace(y_min, y_max, grid_num + 1)[:-1] + grid_size_y / 2
    xx, yy = np.meshgrid(x_grid, y_grid)
    src_points, dst_points = [], []
    for i in range(xx.shape[0]):
        for j in range(xx.shape[1]):
            c = np.column_stack([xx[i, j], yy[i, j]])
            src_points.append(c)
            dst_points.append(c + np.random.normal(
                scale=(grid_size_x + grid_size_y) * tps_noise_scale / 2, size=(1, 2)))
    src_points = np.concatenate(src_points)
    dst_points = np.concatenate(dst_points)
    corners = np.array([[x_min, y_min], [x_min, y_max], [x_max, y_max], [x_max, y_min]])
    src_points = np.concatenate([corners, src_points])
    dst_points = np.concatenate([corners, dst_points])
    tps = _ThinPlateSpline(alpha=alpha)
    tps.fit(src_points, dst_points)
    adata.obsm[key_added] = tps.transform(spatial)


def bbox_min(adata, spatial_key):
    """Per-axis minimum of a slice's bounding box."""
    return adata.obsm[spatial_key].min(axis=0)


def align_bboxes(adata_query, adata_ref, spatial_key):
    """Translate the query slice so its bbox min corner coincides with the
    reference's (rigid translation only; heart partial-overlap frame, 2026-11-23).
    Returns the applied offset."""
    offset = bbox_min(adata_ref, spatial_key) - bbox_min(adata_query, spatial_key)
    adata_query.obsm[spatial_key] = adata_query.obsm[spatial_key] + offset
    return offset


def crop_slices(slice1, slice2, spatial_key, overlay_ratio, axis=1):
    """Crop two slices so they partially overlap along `axis`.

    Each slice keeps its inner region; overlay_ratio controls the shared width.
    overlay_ratio=1.0 => both slices returned unchanged (full-overlap baseline).
    Thresholds use each slice's OWN bounding box (2026-11-23: the heart sections
    have no common coordinate frame; for co-framed pairs like sagittal3 this
    matches the previous shared-bbox formula up to <0.1% width differences).
    """
    if axis not in (0, 1):
        raise ValueError(f"crop_slices only supports axis 0 or 1, got {axis}")
    lo1, hi1 = slice1.obsm[spatial_key][:, axis].min(), slice1.obsm[spatial_key][:, axis].max()
    lo2, hi2 = slice2.obsm[spatial_key][:, axis].min(), slice2.obsm[spatial_key][:, axis].max()
    w1, w2 = hi1 - lo1, hi2 - lo2
    slice_1_low = (1 - overlay_ratio) * w1 / (2 - overlay_ratio) + lo1
    slice_2_high = hi2 - (1 - overlay_ratio) * w2 / (2 - overlay_ratio)
    slice1_crop = slice1[slice1.obsm[spatial_key][:, axis] > slice_1_low, :].copy()
    slice2_crop = slice2[slice2.obsm[spatial_key][:, axis] < slice_2_high, :].copy()
    return slice1_crop, slice2_crop


def perturb_pair(base, exp, value, exp_cfg):
    """Apply one experiment condition to a standardized base pair and return the
    concatenated pair (slice col categorical). Shared by 02_tiscope and
    03_nichecompass so both methods see identical inputs (2026-11-24).

    deformation: TPS-deform slice_1 (seed BASE_SEED + 1000*noise_scale).
    partial:     crop both slices to overlay_ratio (no rotation; dropped 2026-11-23).
    Baseline values (0.0 / 1.0) leave the pair unchanged.
    """
    import anndata as ad
    import pandas as pd

    from config import SLICE_COL, SPATIAL_KEY, REF_SLICE, QUERY_SLICE, BASE_SEED

    m0 = (base.obs[SLICE_COL] == REF_SLICE).to_numpy()
    m1 = (base.obs[SLICE_COL] == QUERY_SLICE).to_numpy()
    s0, s1 = base[m0].copy(), base[m1].copy()

    if exp == "deformation":
        if value > 0.0:
            np.random.seed(BASE_SEED + int(value * 1000))
            tps_deformation(s1, SPATIAL_KEY, SPATIAL_KEY,
                            grid_num=exp_cfg["grid_num"], tps_noise_scale=value,
                            alpha=exp_cfg["tps_alpha"])
    else:
        if value < 1.0:
            s0, s1 = crop_slices(s0, s1, SPATIAL_KEY, value, axis=exp_cfg["crop_axis"])

    adata = ad.concat([s0, s1], join="inner")
    adata.obs[SLICE_COL] = pd.Categorical(adata.obs[SLICE_COL].astype(str))
    return adata
