"""Run CAST on a selection of spatial integration datasets."""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import scipy.sparse as sp

from benchmark import BATCH_KEY, EMB_KEY, SPATIAL_KEY, call_with_supported, launch, log


#
# CAST_MARK 的输入是「按切片拆开的字典」，不是单个 AnnData：
#     coords_raw = {sample: (n_i, 2)}
#     exp_dict   = {sample: (n_i, genes)}   # 必须是稠密矩阵
# 输出同样是字典 {sample: (n_i, dim)}，所以要按细胞位置拼回 adata.obsm。
# CAST 只用表达 + 坐标构图，不需要 raw counts，故 attach_counts=False。

PARAMS = {
    # CAST uses the study-specific KMeans cluster counts.
    "AB": dict(k=8, resolution=0.10, hvg_only=False, attach_counts=False),
    "AD": dict(k=4, resolution=0.02, hvg_only=False, attach_counts=False),
    "RS": dict(k=9, resolution=0.11, hvg_only=True, attach_counts=False),
    "tech2": dict(k=15, resolution=0.15, hvg_only=False, attach_counts=False),
    "heart": dict(k=13, resolution=0.30, hvg_only=False, attach_counts=False),
    "Liulab_heart": dict(k=10, resolution=0.50, hvg_only=False, attach_counts=False),
}


def _as_np(x) -> np.ndarray:
    """CAST 的返回值可能是 torch.Tensor。"""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def _sample_dicts(adata):
    """按切片拆成 CAST 需要的两个字典，并记录每个切片在 adata 中的位置。"""
    batch = adata.obs[BATCH_KEY].astype(str).to_numpy()
    samples = list(dict.fromkeys(batch))          # 保持出现顺序

    xy = np.asarray(adata.obsm[SPATIAL_KEY], dtype=np.float32)
    X = adata.X
    coords, exps, positions = {}, {}, {}

    total_bytes = 0
    for s in samples:
        pos = np.where(batch == s)[0]
        sub = X[pos]
        arr = sub.toarray() if sp.issparse(sub) else np.asarray(sub)
        arr = np.asarray(arr, dtype=np.float32)
        coords[s] = xy[pos]
        exps[s] = arr
        positions[s] = pos
        total_bytes += arr.nbytes

    log(f"  稠密表达字典：{len(samples)} 个切片，合计 {total_bytes / 1024 ** 3:.2f} GB")
    if total_bytes > 8 * 1024 ** 3:
        log("  ⚠ 稠密表达超过 8 GB，CAST_MARK 可能 OOM；建议先降维或分片运行")
    return samples, coords, exps, positions


def run_method(adata, name, p, outdir: Path, args):
    import CAST
    from CAST import CAST_MARK

    log(f"  CAST 版本：{getattr(CAST, '__version__', 'unknown')}")
    outdir.mkdir(parents=True, exist_ok=True)

    samples, coords, exps, positions = _sample_dicts(adata)
    kwargs = json.loads(args.method_kwargs) if args.method_kwargs else {}

    t = time.time()
    embed_dict = call_with_supported(
        CAST_MARK, coords, exps, str(outdir) + "/", gpu_t=args.gpu, **kwargs
    )
    log(f"  CAST_MARK 完成，用时 {time.time() - t:.1f}s")

    first = _as_np(embed_dict[samples[0]])
    dim = first.shape[1]
    emb = np.zeros((adata.n_obs, dim), dtype=np.float32)
    for s in samples:
        v = _as_np(embed_dict[s])
        if v.shape[0] != len(positions[s]):
            raise RuntimeError(
                f"{name}: 切片 {s} 的 embedding 行数 {v.shape[0]} "
                f"与细胞数 {len(positions[s])} 不符"
            )
        emb[positions[s]] = v

    adata.obsm[EMB_KEY] = emb
    log(f"  embedding 拼回：{emb.shape}")
    return adata


if __name__ == "__main__":
    raise SystemExit(launch("CAST", "kmeans", PARAMS, run_method))
