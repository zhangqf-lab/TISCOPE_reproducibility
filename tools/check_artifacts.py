"""Check archived reference identity without loading or executing a model."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def require(ok, key):
    if not ok:
        raise ValueError(f"Check failed for {key}")


def text(x):
    return x.decode("utf8") if isinstance(x, bytes) else str(x)


def index(frame):
    return frame[text(frame.attrs["_index"])]


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(folder, full):
    meta = json.loads((folder / "pairing.json").read_text(encoding="utf-8"))
    require(digest(folder / "model.pt") == meta["model_sha256"], "model SHA256")
    features = (folder / "features.txt").read_text(encoding="utf-8").splitlines()
    require(len(features) == meta["feature_count"], "number of features")
    n, k = meta["shape"]
    with h5py.File(folder / "embedding.h5ad", "r") as ad:
        require("X" not in ad and "raw" not in ad, "compact atlas")
        require([text(x) for x in index(ad["var"])[:]] == features, "gene order")
        obs = ad["obs"]
        names = index(obs)
        latent = ad["obsm/latent"]
        require(len(names) == n and latent.shape == (n, k), "shape")
        require(latent.dtype.name == meta["storage_dtype"], "precision")
        require(all(key in obs for key in meta["obs"]), "obs columns")
        for key in ("spatial", "X_umap"):
            require(ad["obsm"][key].shape[0] == n, key)
        stage = obs["atlas_stage"]
        if isinstance(stage, h5py.Group):
            codes = {text(value): i for i, value in enumerate(stage["categories"][:])}
        pos = 0
        values, ids = hashlib.sha256(), hashlib.sha256()
        for part in meta["stages"]:
            end, label = part["stop"], part["label"]
            require(pos == part["start"] and pos < end <= n, "stage boundaries")
            for a in range(pos, end, 65536):
                b = min(end, a + 65536)
                if isinstance(stage, h5py.Group):
                    require(np.all(stage["codes"][a:b] == codes[label]), label)
                else:
                    require(np.all(stage.asstr()[a:b] == label), label)
                if full:
                    values.update(latent[a:b].tobytes(order="C"))
                    ids.update(b"\n".join(names[a:b]) + b"\n")
            if full:
                require(values.hexdigest() == part["prefix_sha256"], label + " prefix")
            pos = end
        require(pos == n, "coverage")
        if full:
            require(values.hexdigest() == meta["latent_sha256_C_order"], "latent SHA256")
            require(ids.hexdigest() == meta["obs_names_sha256_LF"], "cell identifiers")
    print(folder.name, n, "rows,", k, "latent coordinates,", len(features), "genes, OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path(__file__).resolve().parents[2] / "artifacts")
    parser.add_argument("--full", action="store_true", help="Stream all cell names and latent rows to check their hashes")
    args = parser.parse_args()
    for name in ("figure5", "figure6"):
        check(args.artifacts / name, args.full)
