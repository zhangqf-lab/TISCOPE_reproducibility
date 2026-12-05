#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NicheCompass × 6 个空间组学 benchmark 数据集 

依赖：
    nichecompass、squidpy
    GP 参考文件（OmniPath / NicheNet / MEBOCOST）放在 --gp-root 下：
        {gp_root}/gene_programs/omnipath_lr_network.csv
        {gp_root}/gene_programs/nichenet_lr_network_v2_{species}.csv
        {gp_root}/gene_programs/nichenet_ligand_target_matrix_v2_{species}.csv
        {gp_root}/gene_programs/metabolite_enzyme_sensor_gps/
        {gp_root}/gene_annotations/human_mouse_gene_orthologs.csv
    解析结果按物种缓存到 --gp-cache，重跑不再重算。

用法：
    python run_nichecompass.py --gp-root ./data --datasets AB --gpu 0
    python run_nichecompass.py --list
    python run_nichecompass.py --load-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp


METHOD = "NicheCompass"
DEFAULT_OUT = "./results/NicheCompass"
DEFAULT_CLUSTER_METHOD = "leiden"


COUNTS_KEY = "counts"
SPATIAL_KEY = "spatial"
BATCH_KEY = "batch"
GT_KEY = "gt"
EMB_KEY = "X_embed"
CLUSTER_KEY = "cluster"
NN_KEY = "embed_neighbors"

# 方法把 embedding 写在哪，按优先级探测
EMB_CANDIDATES = ("X_embed", "latent", "SPACE", "X_space", "CAST_embedding",
                  "nichecompass_latent")

DEFAULT_ROOTS = {
    "data1": "/data1/liyuzhe/data",
    "data2": "/data2/liyuzhe/data",
    "liulab": "/data1/ningweixi/HOME/projects/SPACEX-main/202604_rebuttal/experiments",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def call_with_supported(fn, *args, **kwargs):
    """按被调函数的真实签名过滤 kwargs。

    第三方方法（CAST_MARK / SPACE_function / SPACEX_function / NicheCompass）在不同
    版本间关键字参数经常增减，硬传会直接 TypeError，这里只传它认识的。
    """
    import inspect

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    if any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(*args, **kwargs)
    accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
    dropped = sorted(set(kwargs) - set(accepted))
    if dropped:
        log(f"  跳过函数不接受的参数：{dropped}")
    return fn(*args, **accepted)


def _to_csr(x, dtype=np.float32) -> sp.csr_matrix:
    if sp.issparse(x):
        return x.tocsr().astype(dtype)
    return sp.csr_matrix(np.asarray(x, dtype=dtype))


def resolve(tmpl: str, roots: Dict[str, str]) -> Path:
    return Path(tmpl.format(**roots))


def _resolve_optional(tmpl: Optional[str], roots: Dict[str, str]) -> Optional[Path]:
    return None if tmpl is None else resolve(tmpl, roots)


# --------------------------------------------------------------------------- #
# 数据集规格
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DatasetSpec:
    name: str
    path: str                       # 支持 {data1}/{data2}/{liulab} 别名
    batch_key: str
    gt_key: str
    normalize: str = "none"         # "counts_log1p" | "none"（源文件已归一化）
    min_counts: Optional[int] = None
    min_genes: Optional[int] = None
    min_cells: Optional[int] = None
    counts_path: Optional[str] = None
    note: str = ""


DATASETS: Dict[str, DatasetSpec] = {
    "AB": DatasetSpec(
        name="AB",
        path="{data1}/BrainAgingSpatialAtlas_MERFISH/BrainAgingSpatialAtlas_MERFISH.h5ad",
        batch_key="__derived__",
        gt_key="tissue",
        normalize="counts_log1p", min_counts=50, min_cells=10,
        note="counts 在 adata.raw.X；先全图谱过滤+归一化，再取 age∈{4wk,24wk}",
    ),
    "AD": DatasetSpec(
        name="AD",
        path="{data2}/SPACEX/adata_ADmouse.h5ad",
        batch_key="batch",
        gt_key="tissue",
        counts_path="{data2}/SPACEX/adata_ADmouse_counts.h5ad",
        note="仅 8/13 months 的 4 个 control 切片；X 已归一化",
    ),
    "RS": DatasetSpec(
        name="RS",
        path="{data2}/SPACEX/SCP1835/other/2023-05-05-Brain-combined.h5ad",
        batch_key="protocol-replicate",
        gt_key="region",
        note="坐标在 obs[['column','row']]；HVG 子集由各方法自行决定",
    ),
    "tech2": DatasetSpec(
        name="tech2",
        path="{data2}/SPACEX/adata_mouse_brain_tech2.h5ad",
        batch_key="batch",
        gt_key="tissue_refine",
        normalize="counts_log1p", min_genes=1, min_cells=10,
        note="MERFISH + Xenium 跨平台；合并文件缺失时现场重建",
    ),
    "heart": DatasetSpec(
        name="heart",
        path="{data2}/SPACEX/overall_heart_merfish.h5ad",
        batch_key="batch",
        gt_key="communities",
        note="X 已归一化；注意 NicheCompass 读的是 overall_heart_counts_merfish.h5ad",
    ),
    "Liulab_heart": DatasetSpec(
        name="Liulab_heart",
        path="{liulab}/heart_injury_benchmark/data/adata_processed.h5ad",
        batch_key="batch",
        gt_key="structure",
        note="心脏损伤 benchmark；cluster 对 structure",
    ),
}


@dataclass
class LoadOptions:
    """对数据加载的少量覆盖项（None 表示用 DatasetSpec 的默认值）。"""

    path: Optional[str] = None
    counts_path: Optional[str] = None
    hvg_only: bool = False
    normalize: Optional[str] = None
    attach_counts: bool = True      # False 时不加载外部 counts 文件


# --------------------------------------------------------------------------- #
# 预处理
# --------------------------------------------------------------------------- #
def _prepare(adata: ad.AnnData, spec: DatasetSpec, opts: LoadOptions) -> ad.AnnData:
    """过滤 + 归一化，顺序与参数对齐原 notebook。

    返回后：adata.X 一定是「建模输入」，layers['counts'] 一定是原始 counts。
    """
    adata.var_names_make_unique()

    if COUNTS_KEY not in adata.layers:
        adata.layers[COUNTS_KEY] = _to_csr(adata.X)
    else:
        adata.layers[COUNTS_KEY] = _to_csr(adata.layers[COUNTS_KEY])

    if opts.hvg_only:
        if "highly_variable" in adata.var:
            mask = adata.var["highly_variable"].to_numpy(dtype=bool)
            adata = adata[:, mask].copy()
            log(f"  [{spec.name}] HVG 子集 -> {adata.n_vars} genes")
        else:
            log(f"  [{spec.name}] 缺少 highly_variable 列，跳过高变基因筛选")

    if spec.min_counts is not None or spec.min_genes is not None:
        sc.pp.filter_cells(adata, min_counts=spec.min_counts, min_genes=spec.min_genes)
    if spec.min_cells is not None:
        sc.pp.filter_genes(adata, min_cells=spec.min_cells)

    adata.layers[COUNTS_KEY] = _to_csr(adata.layers[COUNTS_KEY])

    normalize = opts.normalize or spec.normalize
    if normalize == "counts_log1p":
        adata.X = adata.layers[COUNTS_KEY].copy()
        sc.pp.normalize_total(adata)      # 与 notebook 一致：默认按中位数归一（非 1e4）
        sc.pp.log1p(adata)
    else:
        adata.X = _to_csr(adata.X)

    return adata


def _standardize(adata: ad.AnnData, spec: DatasetSpec) -> ad.AnnData:
    """压成统一 schema 并做一致性校验。"""
    if SPATIAL_KEY not in adata.obsm:
        raise KeyError(
            f"{spec.name}: 缺少 obsm['{SPATIAL_KEY}']。坐标可能存放在 obsm['X_spatial'] "
            f"或 obs[['column','row']]，需在 loader 里显式赋值。"
        )

    xy = np.asarray(adata.obsm[SPATIAL_KEY], dtype=np.float32)[:, :2]
    keep = np.isfinite(xy).all(axis=1)
    if not keep.all():
        log(f"  [{spec.name}] 丢弃 {int((~keep).sum())} 个坐标为 NaN 的细胞")
        adata = adata[keep].copy()
        xy = xy[keep]
    adata.obsm[SPATIAL_KEY] = xy
    adata.obs_names_make_unique()

    if BATCH_KEY not in adata.obs:
        raise KeyError(f"{spec.name}: 缺少 obs['{BATCH_KEY}']，loader 未设置 batch。")
    adata.obs[BATCH_KEY] = adata.obs[BATCH_KEY].astype(str).astype("category")

    if GT_KEY not in adata.obs:
        if spec.gt_key not in adata.obs:
            raise KeyError(
                f"{spec.name}: 找不到 ground truth 列 '{spec.gt_key}'，"
                f"现有列为 {list(adata.obs.columns)}"
            )
        adata.obs[GT_KEY] = adata.obs[spec.gt_key]
    adata.obs[GT_KEY] = adata.obs[GT_KEY].astype(str).astype("category")

    adata.uns["dataset"] = spec.name
    adata.uns["gt_source"] = spec.gt_key
    return adata


# --------------------------------------------------------------------------- #
# 各数据集 loader
# --------------------------------------------------------------------------- #
def load_AB(spec: DatasetSpec, roots: Dict[str, str], opts: LoadOptions) -> ad.AnnData:
    adata = sc.read_h5ad(resolve(opts.path or spec.path, roots))

    adata.var["feature_id"] = adata.var_names.astype(str)
    adata.var_names = adata.var["feature_name"].astype(str)
    adata.var_names_make_unique()
    adata.obsm[SPATIAL_KEY] = np.asarray(adata.obsm["X_spatial"], dtype=np.float32)

    src = adata.raw.X if adata.raw is not None else adata.X
    adata.layers[COUNTS_KEY] = _to_csr(src)      # 按位置赋值，与 notebook 一致
    adata.X = adata.layers[COUNTS_KEY].copy()

    adata = _prepare(adata, spec, opts)
    adata = adata[adata.obs["age"].isin(["4wk", "24wk"])].copy()

    adata.obs[BATCH_KEY] = (
        adata.obs["donor_id"].astype(str) + "-slice_" + adata.obs["slice"].astype(str)
    )
    return _standardize(adata, spec)


def load_AD(spec: DatasetSpec, roots: Dict[str, str], opts: LoadOptions) -> ad.AnnData:
    sections = [
        "8months-control-replicate_1", "8months-control-replicate_2",
        "13months-control-replicate_1", "13months-control-replicate_2",
    ]
    adata = sc.read_h5ad(resolve(opts.path or spec.path, roots))
    adata = adata[adata.obs["label"].isin(sections)].copy()

    counts_path = _resolve_optional(opts.counts_path or spec.counts_path, roots)
    if opts.attach_counts and counts_path is not None and counts_path.exists():
        cnt = sc.read_h5ad(counts_path)
        try:
            sub = cnt[adata.obs_names, adata.var_names]
            adata.layers[COUNTS_KEY] = _to_csr(
                sub.layers[COUNTS_KEY] if COUNTS_KEY in sub.layers else sub.X
            )
            log(f"  [{spec.name}] counts 来自 {counts_path.name}")
        except Exception:
            if cnt.shape == adata.shape:
                adata.layers[COUNTS_KEY] = _to_csr(
                    cnt.layers[COUNTS_KEY] if COUNTS_KEY in cnt.layers else cnt.X
                )
                log(f"  [{spec.name}] counts 按位置对齐（细胞名不一致）")
            else:
                log(f"  [{spec.name}] counts 形状不符，忽略：{cnt.shape} vs {adata.shape}")

    adata = _prepare(adata, spec, opts)
    return _standardize(adata, spec)


def load_RS(spec: DatasetSpec, roots: Dict[str, str], opts: LoadOptions) -> ad.AnnData:
    adata = sc.read_h5ad(resolve(opts.path or spec.path, roots))
    adata.X = _to_csr(adata.X)

    adata = adata[adata.obs.dropna().index].copy()
    if "raw" in adata.layers:
        adata.layers[COUNTS_KEY] = _to_csr(adata.layers["raw"])
    adata.obsm[SPATIAL_KEY] = adata.obs[["column", "row"]] \
        .apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    adata.obs[BATCH_KEY] = adata.obs["protocol-replicate"].astype(str)

    adata = _prepare(adata, spec, opts)
    return _standardize(adata, spec)


TECH2_TISSUE_MAP = {
    "CA": "HPF", "CTXpl": "Isocortex", "CTXsp": "CTXsp", "DG": "HPF", "FC": "Isocortex",
    "HPF": "HPF", "HY": "HY", "Isocortex": "Isocortex", "OLF": "OLF", "PAL": "PAL",
    "STR": "STR", "TH": "TH", "V3": "V3", "VL": "TH", "VS": "STR",
    "brain-unassigned": "unassigned", "cm": "cm", "eps": "eps",
    "fiber tracts-unassigned": "unassigned", "lfbs": "lfbs", "mfbs": "mfbs",
    "scwm": "scwm", "unassigned": "unassigned",
}


def _build_tech2(roots: Dict[str, str]) -> ad.AnnData:
    a1 = sc.read_h5ad(resolve("{data2}/SPACEX/adata_Zhuang_tech.h5ad", roots))
    a2 = sc.read_h5ad(
        resolve("{data2}/SPACEX/adata_multisection_nuclei_r1_with_annotations.h5ad", roots)
    )
    a2.X = _to_csr(a2.layers["raw"])
    a2.obs["tissue"] = a2.obs["region_level2"].astype(str)

    adata = ad.concat([a1, a2], join="inner", label=BATCH_KEY, keys=["MERFISH", "Xenium"])
    refined = adata.obs["tissue"].astype(str).map(TECH2_TISSUE_MAP)
    adata.obs["tissue_refine"] = refined.fillna("unassigned").astype("category")
    return adata


def load_tech2(spec: DatasetSpec, roots: Dict[str, str], opts: LoadOptions) -> ad.AnnData:
    path = resolve(opts.path or spec.path, roots)
    if path.exists():
        adata = sc.read_h5ad(path)
    else:
        log(f"  [{spec.name}] 合并文件不存在，现场重建：{path}")
        adata = _build_tech2(roots)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            adata.write_h5ad(path)
        except Exception as exc:
            log(f"  [{spec.name}] 缓存失败（不影响本次运行）：{exc}")

    adata = _prepare(adata, spec, opts)
    return _standardize(adata, spec)


def load_heart(spec: DatasetSpec, roots: Dict[str, str], opts: LoadOptions) -> ad.AnnData:
    adata = sc.read_h5ad(resolve(opts.path or spec.path, roots))
    adata.X = _to_csr(adata.X)

    counts_path = _resolve_optional(opts.counts_path or spec.counts_path, roots)
    if opts.attach_counts and counts_path is not None and counts_path.exists():
        cnt = sc.read_h5ad(counts_path)
        try:
            sub = cnt[adata.obs_names, adata.var_names]
            adata.layers[COUNTS_KEY] = _to_csr(
                sub.layers[COUNTS_KEY] if COUNTS_KEY in sub.layers else sub.X
            )
            log(f"  [{spec.name}] counts 来自 {counts_path.name}")
        except Exception as exc:
            log(f"  [{spec.name}] counts 文件对齐失败，回退用 X：{exc}")

    adata = _prepare(adata, spec, opts)
    return _standardize(adata, spec)


def load_Liulab_heart(spec: DatasetSpec, roots: Dict[str, str],
                         opts: LoadOptions) -> ad.AnnData:
    adata = sc.read_h5ad(resolve(opts.path or spec.path, roots))
    adata.var_names_make_unique()
    adata.X = _to_csr(adata.X)
    adata = _prepare(adata, spec, opts)
    return _standardize(adata, spec)


LOADERS: Dict[str, Callable[[DatasetSpec, Dict[str, str], LoadOptions], ad.AnnData]] = {
    "AB": load_AB,
    "AD": load_AD,
    "RS": load_RS,
    "tech2": load_tech2,
    "heart": load_heart,
    "Liulab_heart": load_Liulab_heart,
}


def load_dataset(name: str, roots: Dict[str, str], opts: Optional[LoadOptions] = None
                 ) -> ad.AnnData:
    return LOADERS[name](DATASETS[name], roots, opts or LoadOptions())


# --------------------------------------------------------------------------- #
# embedding / 聚类 / 落盘
# --------------------------------------------------------------------------- #
def extract_embedding(adata: ad.AnnData, name: str) -> ad.AnnData:
    """把方法写在不同 key 下的 embedding 统一搬到 obsm['X_embed']。"""
    for key in EMB_CANDIDATES:
        if key not in adata.obsm:
            continue
        emb = adata.obsm[key]
        emb = emb.toarray() if sp.issparse(emb) else np.asarray(emb)
        if emb.ndim == 2 and emb.shape[0] == adata.n_obs:
            adata.obsm[EMB_KEY] = emb.astype(np.float32)
            if key != EMB_KEY:
                log(f"  [{name}] embedding: obsm['{key}'] -> obsm['{EMB_KEY}']")
            return adata
    raise KeyError(
        f"{name}: 找不到可用 embedding（已探测 {EMB_CANDIDATES}）。"
        f"现有 obsm: {list(adata.obsm.keys())}"
    )


def _leiden_flavor() -> str:
    try:
        import leidenalg  # noqa: F401
        return "leidenalg"
    except ImportError:
        try:
            import igraph  # noqa: F401
            return "igraph"
        except ImportError as exc:
            raise SystemExit(
                "leiden 需要 leidenalg 或 igraph：pip install leidenalg"
            ) from exc


def _relabel_by_size(adata: ad.AnnData, key: str = CLUSTER_KEY) -> None:
    """按簇大小重编号，保证跨数据集 / 跨方法的标签命名稳定可比。"""
    codes = adata.obs[key].astype(str)
    order = codes.value_counts().index.tolist()
    mapping = {old: str(i) for i, old in enumerate(order)}
    adata.obs[key] = pd.Categorical(codes.map(mapping), categories=[mapping[o] for o in order])


def cluster_embedding(adata: ad.AnnData, resolution: float, method: str = "leiden",
                      n_clusters: Optional[int] = None, seed: int = 0) -> ad.AnnData:
    sc.pp.neighbors(adata, use_rep=EMB_KEY, n_neighbors=15,
                    key_added=NN_KEY, random_state=seed)

    used = method
    if method == "leiden":
        sc.tl.leiden(adata, resolution=resolution, neighbors_key=NN_KEY,
                     key_added=CLUSTER_KEY, random_state=seed, flavor=_leiden_flavor())
    elif method == "louvain":
        if hasattr(sc.tl, "louvain"):
            sc.tl.louvain(adata, resolution=resolution, neighbors_key=NN_KEY,
                          key_added=CLUSTER_KEY, random_state=seed)
        else:
            # scanpy >= 1.11 移除了 sc.tl.louvain。同分辨率的 leiden 是最接近的替代，
            # 但不是同一个算法，所以这里显式告警，并在 uns 里记下实际用的是什么。
            log(f"  ⚠ scanpy {sc.__version__} 无 sc.tl.louvain，回退 leiden(res={resolution})")
            sc.tl.leiden(adata, resolution=resolution, neighbors_key=NN_KEY,
                         key_added=CLUSTER_KEY, random_state=seed, flavor=_leiden_flavor())
            used = "leiden(fallback from louvain)"
    elif method == "kmeans":
        from sklearn.cluster import KMeans
        if n_clusters is None:
            raise ValueError("kmeans 需要 n_clusters")
        labels = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(
            adata.obsm[EMB_KEY]
        )
        adata.obs[CLUSTER_KEY] = pd.Categorical(labels.astype(str))
    else:
        raise ValueError(f"未知聚类方法：{method}")

    _relabel_by_size(adata)
    adata.uns["cluster_method"] = used
    adata.uns["cluster_resolution"] = float(resolution)
    return adata


def save_outputs(adata: ad.AnnData, name: str, outdir: Path,
                 compress: bool = True) -> Dict[str, Path]:
    outdir.mkdir(parents=True, exist_ok=True)

    for col in adata.obs.columns:
        if adata.obs[col].dtype == object:
            adata.obs[col] = adata.obs[col].astype(str)

    paths = {
        "adata": outdir / f"adata_{name}.h5ad",
        "embedding": outdir / f"embedding_{name}.npy",
        "embedding_index": outdir / f"embedding_{name}_index.csv",
        "cluster": outdir / f"cluster_{name}.csv",
    }

    adata.write_h5ad(paths["adata"], compression="gzip" if compress else None)

    np.save(paths["embedding"], np.asarray(adata.obsm[EMB_KEY], dtype=np.float32))
    pd.DataFrame({"cell": adata.obs_names}).to_csv(paths["embedding_index"], index=False)

    pd.DataFrame({
        "cell": adata.obs_names,
        CLUSTER_KEY: adata.obs[CLUSTER_KEY].astype(str).to_numpy(),
        GT_KEY: adata.obs[GT_KEY].astype(str).to_numpy(),
        BATCH_KEY: adata.obs[BATCH_KEY].astype(str).to_numpy(),
    }).to_csv(paths["cluster"], index=False)

    return paths


# --------------------------------------------------------------------------- #
# CLI + 驱动
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=f"{METHOD} × 6 个空间组学 benchmark 数据集",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--datasets", default="all",
                   help="逗号分隔，或 all：" + ", ".join(DATASETS))
    p.add_argument("--out-root", default=DEFAULT_OUT, help="结果根目录")
    p.add_argument("--cluster-method", default=DEFAULT_CLUSTER_METHOD,
                   choices=["leiden", "louvain", "kmeans"], help="embedding 上的聚类方式")
    p.add_argument("--resolution", type=float, default=None,
                   help="覆盖 PARAMS 里的分辨率")
    p.add_argument("--n-clusters", type=int, default=None, help="覆盖 kmeans 的 k")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--root", action="append", default=[], metavar="KEY=PATH",
                   help="覆盖数据根目录别名，可重复，如 --root data2=/data2/liyuzhe/data")
    p.add_argument("--method-kwargs", default="", help="透传给方法的 JSON 参数")
    p.add_argument("--gpu", type=int, default=0, help="GPU 编号")
    p.add_argument("--no-umap", action="store_true", help="跳过 UMAP")
    p.add_argument("--no-compression", action="store_true", help="h5ad 不压缩")
    p.add_argument("--skip-existing", action="store_true", help="已有结果则跳过")
    p.add_argument("--load-only", action="store_true", help="只跑加载+预处理，校验数据路径")
    p.add_argument("--list", action="store_true", help="列出数据集与参数后退出")
    p.add_argument("--fail-fast", action="store_true", help="任一数据集失败立即退出")
    p.add_argument("--gp-root", default="./data",
                   help="含 gene_programs / gene_annotations 的目录")
    p.add_argument("--gp-cache", default="./.gp_cache", help="GP 字典 pickle 缓存目录")
    p.add_argument("--refresh-gp", action="store_true", help="强制重建 GP 字典")
    p.add_argument("--epochs", type=int, default=400, help="训练轮数")
    return p.parse_args(argv)


def _merge_roots(items: List[str]) -> Dict[str, str]:
    roots = dict(DEFAULT_ROOTS)
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--root 需要 KEY=PATH 形式，收到：{item}")
        key, val = item.split("=", 1)
        roots[key] = val
    return roots


def _print_table(roots: Dict[str, str]) -> None:
    print(f"{METHOD} —— 数据集与参数")
    for name, spec in DATASETS.items():
        p = PARAMS.get(name, {})
        extra = " ".join(f"{k}={v}" for k, v in p.items() if not k.startswith("data"))
        print(f"  {name:16s} gt={spec.gt_key:16s} {extra}")
        print(f"  {'':16s} {resolve(p.get('data_path', spec.path), roots)}")


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    roots = _merge_roots(args.root)

    if args.list:
        _print_table(roots)
        return 0

    names = list(DATASETS) if args.datasets.strip() == "all" else [
        n.strip() for n in args.datasets.split(",") if n.strip()
    ]
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        raise SystemExit(f"未知数据集：{unknown}；可选：{list(DATASETS)}")

    out_root = Path(args.out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    sc.settings.verbosity = 1
    failures = []

    for name in names:
        spec = DATASETS[name]
        p = PARAMS.get(name, {})
        log(f"=== [{METHOD}] {name} ===")
        t0 = time.time()
        try:
            if args.skip_existing and (out_root / f"adata_{name}.h5ad").exists():
                log(f"  [{name}] 已存在结果，跳过")
                continue

            opts = LoadOptions(path=p.get("data_path"),
                               counts_path=p.get("counts_path"),
                               hvg_only=bool(p.get("hvg_only", False)),
                               attach_counts=bool(p.get("attach_counts", True)))
            adata = load_dataset(name, roots, opts)
            log(f"  [{name}] {adata.n_obs} cells x {adata.n_vars} genes | "
                f"{adata.obs[BATCH_KEY].nunique()} batches | "
                f"{adata.obs[GT_KEY].nunique()} gt classes")

            if args.load_only:
                continue

            n_before = adata.n_obs
            adata = run_method(adata, name, p, out_root / "model" / name, args)
            if adata.n_obs != n_before:
                raise RuntimeError(
                    f"{name}: 方法改变了细胞数（{n_before} -> {adata.n_obs}），embedding 无法对齐")
            adata = extract_embedding(adata, name)

            resolution = (args.resolution if args.resolution is not None
                          else p.get("resolution", 1.0))
            k = args.n_clusters if args.n_clusters is not None else p.get("k")
            adata = cluster_embedding(adata, resolution, method=args.cluster_method,
                                      n_clusters=k, seed=args.seed)

            if not args.no_umap:
                sc.tl.umap(adata, neighbors_key=NN_KEY, random_state=args.seed)

            paths = save_outputs(adata, name, out_root,
                                 compress=not args.no_compression)
            log(f"  [{name}] 完成：{adata.obs[CLUSTER_KEY].nunique()} 个簇 | "
                f"{time.time() - t0:.1f}s -> {paths['adata'].name}")

        except Exception as exc:
            failures.append({"dataset": name, "method": METHOD,
                             "error": f"{type(exc).__name__}: {exc}"})
            log(f"  [{name}] 失败：{type(exc).__name__}: {exc}")
            traceback.print_exc()
            if args.fail_fast:
                return 1

    if failures:
        pd.DataFrame(failures).to_csv(out_root / "failed.csv", index=False)
        log(f"失败 {len(failures)} 个，详见 {out_root / 'failed.csv'}")
        return 1
    log(f"全部完成，结果在 {out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# =========================================================================== #
# 方法区：NicheCompass
# =========================================================================== #

ADJ_KEY = "spatial_connectivities"
LATENT_KEY = "nichecompass_latent"

PARAMS = {
    # species / resolution / edge_batch_size 取自对应 notebook
    "AB": dict(species="mouse", resolution=0.18, edge_batch_size=4096, n_svg=None),
    "AD": dict(species="mouse", resolution=0.05, edge_batch_size=4096, n_svg=None),
    "RS": dict(species="mouse", resolution=0.10, edge_batch_size=2048, n_svg=3000,
               min_cell_gene_thresh_ratio=0.005),
    "tech2": dict(species="mouse", resolution=0.25, edge_batch_size=4096, n_svg=None),
    # heart 是 human，且必须读带 counts 的版本
    "heart": dict(species="human", resolution=0.208, edge_batch_size=4096, n_svg=None,
                     data_path="{data2}/SPACEX/overall_heart_counts_merfish.h5ad"),
    "Liulab_heart": dict(species="mouse", resolution=0.20, edge_batch_size=4096,
                            n_svg=None),
}

# 6 个 notebook 完全一致的模型/训练超参，故不放进 PARAMS
MODEL_KWARGS = dict(
    counts_key=COUNTS_KEY,
    adj_key=ADJ_KEY,
    cat_covariates_keys=[BATCH_KEY],
    cat_covariates_embeds_injection=["gene_expr_decoder"],
    cat_covariates_embeds_nums=[3],
    cat_covariates_no_edges=[True],
    conv_layer_encoder="gatv2conv",
    active_gp_thresh_ratio=0.01,
    latent_key=LATENT_KEY,
)
TRAIN_KWARGS = dict(
    n_epochs=400,
    n_epochs_all_gps=25,
    lr=0.001,
    lambda_edge_recon=500000.0,
    lambda_gene_expr_recon=300.0,
    lambda_l1_masked=0.0,
    n_sampled_neighbors=4,
    use_cuda_if_available=True,
    verbose=False,
)


def build_disconnected_graph(adata: ad.AnnData, name: str, n_neighs: int = 4) -> None:
    """按切片分开建图，再按细胞位置拼回全局块对角矩阵。

    比 notebook 里的 hstack 写法更稳：不要求细胞在 adata 中按切片连续排列。
    """
    import squidpy as sq

    xy = np.asarray(adata.obsm[SPATIAL_KEY], dtype=np.float32)
    batch = adata.obs[BATCH_KEY].astype(str).to_numpy()
    n = adata.n_obs

    rows, cols, vals = [], [], []
    for b in dict.fromkeys(batch):
        pos = np.where(batch == b)[0]
        sub = ad.AnnData(
            X=sp.csr_matrix((len(pos), 1), dtype=np.float32),
            obs=pd.DataFrame(index=[str(i) for i in range(len(pos))]),
        )
        sub.obsm[SPATIAL_KEY] = xy[pos]
        sq.gr.spatial_neighbors(sub, coord_type="generic",
                                spatial_key=SPATIAL_KEY, n_neighs=n_neighs)
        A = sub.obsp["spatial_connectivities"].tocoo()
        rows.append(pos[A.row])
        cols.append(pos[A.col])
        vals.append(A.data.astype(np.float32))

    A = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    ).tocsr()
    adata.obsp[ADJ_KEY] = A.maximum(A.T)          # 对称化
    log(f"  [{name}] 空间图：{len(set(batch))} 个连通块，{adata.obsp[ADJ_KEY].nnz} 条边")


def select_svgs(adata: ad.AnnData, name: str, n_svg: int, ratio: float) -> ad.AnnData:
    """按 Moran's I 取前 n_svg 个空间高变基因（只有 RS 的 notebook 这么做）。"""
    import squidpy as sq

    min_cells = int(adata.n_obs * ratio)
    log(f"  [{name}] 基因过滤 min_cells={min_cells} -> 前 {n_svg} 个 SVG")
    sc.pp.filter_genes(adata, min_cells=min_cells)

    t = time.time()
    sq.gr.spatial_autocorr(adata, mode="moran", genes=adata.var_names)
    svg = adata.uns["moranI"].index[:n_svg].tolist()
    adata = adata[:, adata.var_names.isin(svg)].copy()
    log(f"  [{name}] Moran's I 完成（{time.time() - t:.0f}s），保留 {adata.n_vars} genes")
    return adata


def _gp_files(gp_root: Path) -> dict:
    return {
        "omnipath": str(gp_root / "gene_programs" / "omnipath_lr_network.csv"),
        "nichenet_lr":
            str(gp_root / "gene_programs" / "nichenet_lr_network_v2_{species}.csv"),
        "nichenet_matrix":
            str(gp_root / "gene_programs" / "nichenet_ligand_target_matrix_v2_{species}.csv"),
        "mebocost_dir": str(gp_root / "gene_programs" / "metabolite_enzyme_sensor_gps"),
        "orthologs": str(gp_root / "gene_annotations" / "human_mouse_gene_orthologs.csv"),
    }


def build_gp_dict(species: str, gp_root: Path, cache_dir: Path, force: bool = False
                  ) -> dict:
    """返回 combined_gp_dict。按物种缓存到 pickle —— 抽取要好几分钟，重跑不该重算。"""
    import pickle

    cache = cache_dir / f"gp_{species}.pkl"
    if cache.exists() and not force:
        with open(cache, "rb") as f:
            gp_dict = pickle.load(f)
        log(f"  GP 字典来自缓存 {cache.name}（{len(gp_dict)} 个 gene program）")
        return gp_dict

    from nichecompass.utils import (
        extract_gp_dict_from_mebocost_ms_interactions,
        extract_gp_dict_from_nichenet_lrt_interactions,
        extract_gp_dict_from_omnipath_lr_interactions,
        filter_and_combine_gp_dict_gps_v2,
    )

    files = _gp_files(gp_root)
    missing = [v for k, v in files.items()
               if not k.endswith("_dir") and not Path(v.format(species=species)).exists()]
    if missing:
        raise FileNotFoundError(
            "GP 参考文件缺失，请检查 --gp-root（默认 ./data）：\n  " + "\n  ".join(missing)
        )

    log(f"  抽取 GP 字典（species={species}，首次运行较慢）…")
    omnipath = call_with_supported(
        extract_gp_dict_from_omnipath_lr_interactions,
        species=species, load_from_disk=True, save_to_disk=True,
        lr_network_file_path=files["omnipath"],
        gene_orthologs_mapping_file_path=files["orthologs"],
        plot_gp_gene_count_distributions=False,
    )
    nichenet = call_with_supported(
        extract_gp_dict_from_nichenet_lrt_interactions,
        species=species, version="v2", keep_target_genes_ratio=1.0,
        max_n_target_genes_per_gp=250, load_from_disk=True, save_to_disk=True,
        lr_network_file_path=files["nichenet_lr"].format(species=species),
        ligand_target_matrix_file_path=files["nichenet_matrix"].format(species=species),
        gene_orthologs_mapping_file_path=files["orthologs"],
        plot_gp_gene_count_distributions=False,
    )
    mebocost = call_with_supported(
        extract_gp_dict_from_mebocost_ms_interactions,
        dir_path=files["mebocost_dir"], species=species,
        plot_gp_gene_count_distributions=False,
    )

    gp_dict = filter_and_combine_gp_dict_gps_v2(
        [omnipath, nichenet, mebocost], verbose=True
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(gp_dict, f)
    log(f"  GP 字典：{len(gp_dict)} 个 gene program，已缓存到 {cache}")
    return gp_dict


def run_method(adata, name, p, outdir: Path, args):
    from nichecompass.models import NicheCompass
    from nichecompass.utils import add_gps_from_gp_dict_to_adata

    outdir.mkdir(parents=True, exist_ok=True)

    # 1) counts 必须是 float32 csr
    if COUNTS_KEY not in adata.layers:
        raise KeyError(f"{name}: 缺少 layers['{COUNTS_KEY}']，NicheCompass 需要原始计数")
    adata.layers[COUNTS_KEY] = _to_csr(adata.layers[COUNTS_KEY])

    # 2) 先建图，再做基因筛选 —— 与 notebook 顺序一致
    build_disconnected_graph(adata, name)

    # 3) 只有 RS 走 Moran's I 选基因
    if p.get("n_svg"):
        adata = select_svgs(adata, name, int(p["n_svg"]),
                            float(p.get("min_cell_gene_thresh_ratio", 0.005)))

    # 4) GP 字典 + 挂到 adata
    gp_dict = build_gp_dict(p["species"], Path(args.gp_root), Path(args.gp_cache),
                            force=args.refresh_gp)
    add_gps_from_gp_dict_to_adata(
        gp_dict=gp_dict, adata=adata,
        gp_targets_mask_key="nichecompass_gp_targets",
        gp_targets_categories_mask_key="nichecompass_gp_targets_categories",
        gp_sources_mask_key="nichecompass_gp_sources",
        gp_sources_categories_mask_key="nichecompass_gp_sources_categories",
        gp_names_key="nichecompass_gp_names",
        min_genes_per_gp=2, min_source_genes_per_gp=1, min_target_genes_per_gp=1,
    )
    n_active = len(adata.uns.get("nichecompass_active_gp_names", []))
    log(f"  [{name}] 活跃 GP：{n_active} / {adata.obsm['nichecompass_gp_targets'].shape[-1]}")

    # 5) 建模
    model = call_with_supported(NicheCompass, adata, **MODEL_KWARGS)

    train_kwargs = dict(TRAIN_KWARGS)
    train_kwargs["edge_batch_size"] = int(p.get("edge_batch_size", 4096))
    train_kwargs["n_epochs"] = int(args.epochs)
    if args.method_kwargs:
        train_kwargs.update(json.loads(args.method_kwargs))

    t = time.time()
    call_with_supported(model.train, **train_kwargs)
    log(f"  [{name}] 训练完成，用时 {(time.time() - t) / 60:.1f} min")

    # 6) embedding 搬回原 adata（保住 gt / batch / spatial）
    emb = np.asarray(model.adata.obsm[LATENT_KEY], dtype=np.float32)
    if emb.shape[0] != adata.n_obs:
        raise RuntimeError(f"{name}: latent 行数 {emb.shape[0]} 与细胞数 {adata.n_obs} 不符")
    adata.obsm[LATENT_KEY] = emb
    log(f"  [{name}] embedding：{emb.shape}")
    return adata


