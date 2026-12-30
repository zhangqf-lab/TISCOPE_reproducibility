"""Run TISCOPE on a selection of spatial integration datasets."""
from __future__ import annotations

import json
from pathlib import Path

from benchmark import call_with_supported, launch


PARAMS = {
    "AB": dict(resolution=0.10, hvg_only=False),
    "AD": dict(resolution=0.02, hvg_only=False),
    "RS": dict(resolution=0.11, hvg_only=True, batch_size=2048, lr=0.006),
    "tech2": dict(resolution=0.15, hvg_only=False, batch_size=1024),
    "heart": dict(resolution=0.30, hvg_only=False),
    "Liulab_heart": dict(resolution=0.50, hvg_only=False, batch_size=2048),
}


def run_method(adata, name, p, outdir: Path, args):
    from tiscope import TISCOPE_integration as fn

    outdir.mkdir(parents=True, exist_ok=True)
    kwargs = json.loads(args.method_kwargs) if args.method_kwargs else {}
    for key in ("batch_size", "lr", "alpha", "knn_corrected", "use_MAN"):
        if p.get(key) is not None:
            kwargs.setdefault(key, p[key])
    kwargs.setdefault("GPU", args.gpu)
    kwargs.setdefault("verbose", True)

    return call_with_supported(fn, adata, outdir=str(outdir), **kwargs)


if __name__ == "__main__":
    raise SystemExit(launch("TISCOPE", "louvain", PARAMS, run_method))
