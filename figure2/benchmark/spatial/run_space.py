"""Run SPACE on a selection of spatial integration datasets."""
from __future__ import annotations

import json
from pathlib import Path

from benchmark import call_with_supported, launch


PARAMS = {
    # AB / Liulab 的 SPACE notebook 没做聚类，resolution 沿用同数据集其他 notebook 的实测值
    "AB": dict(resolution=0.10, hvg_only=False,
               knn_corrected=False, use_MAN=False),
    "AD": dict(resolution=0.02, hvg_only=False,
               knn_corrected=False, use_MAN=False),
    "RS": dict(resolution=0.165, hvg_only=True, batch_size=2048,
               knn_corrected=False, use_MAN=False),
    "tech2": dict(resolution=0.13, hvg_only=False, batch_size=1024,
                  knn_corrected=False, use_MAN=False),
    "heart": dict(resolution=0.275, hvg_only=False,
                     knn_corrected=False, use_MAN=False),
    "Liulab_heart": dict(resolution=0.50, hvg_only=False, batch_size=4096,
                            knn_corrected=False, use_MAN=False),
}


def run_method(adata, name, p, outdir: Path, args):
    from space.function import SPACEX_function as fn

    outdir.mkdir(parents=True, exist_ok=True)
    kwargs = json.loads(args.method_kwargs) if args.method_kwargs else {}
    for key in ("batch_size", "lr", "alpha", "knn_corrected", "use_MAN"):
        if p.get(key) is not None:
            kwargs.setdefault(key, p[key])
    kwargs.setdefault("GPU", args.gpu)
    kwargs.setdefault("verbose", True)

    return call_with_supported(fn, adata, outdir=str(outdir), **kwargs)


if __name__ == "__main__":
    raise SystemExit(launch("SPACE", "louvain", PARAMS, run_method))
