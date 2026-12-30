"""Score new runs in a single evaluation environment, keeping study tables intact."""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

HERE = Path(__file__).resolve().parent
SPATIAL = ["TISCOPE", "NicheCompass", "CAST", "CellCharter", "BANKSY", "STAligner", "SPACE"]
BASELINES = {
    "pca": "PCA", "scalex": "SCALEX", "scarches": "scArches",
    "scgpt_zeroshot": "scGPT (zeroshot)", "scgpt_finetune": "scGPT (finetune)",
    "nicheformer_zeroshot": "Nicheformer (zeroshot)", "nicheformer_finetune": "Nicheformer (finetune)"
}
DATASETS = {"AB": "AB", "AD": "AD", "heart": "heart", "RS": "mouse_brain_RS",
            "tech2": "mouse_brain_tech2"}
SCORES = ["Batch correction", "Bio conservation", "Over-correction prevention", "Total"]


def load(method, key):
    """Read a single fit and, for injury OPS, its UMAP coordinates."""
    injury = key == "Liulab_heart"
    xy = None
    if method in SPATIAL:
        folder = HERE.parent / "spatial" / "results" / method
        emb = folder / f"adata_{key}.h5ad"
        obj = ad.read_h5ad(emb, backed="r")
        try:
            if not obj.obs_names.is_unique:
                raise ValueError(f"Duplicate cell identifiers in {emb}")
            obs = obj.obs[["gt", "batch", "cluster"]].copy()
            z = np.asarray(obj.obsm["X_embed"])
            if injury:
                xy = np.asarray(obj.obsm["X_umap"])
                obs["gt"] = obj.obs["structure_condition"]
        finally:
            obj.file.close()
    else:
        root = HERE.parent / "nonspatial" / "results"
        candidates = list(root.rglob(f"{method}.{DATASETS.get(key, key)}.emb.npy"))
        if len(candidates) != 1:
            raise ValueError(f"Expected one {method} embedding for {key}, found {candidates}")
        emb = candidates[0]
        csv = emb.with_name(emb.name.replace(".emb.npy", ".cluster.csv"))
        obs = pd.read_csv(csv, dtype=str, keep_default_na=False).set_index("cell", verify_integrity=True)
        z = np.load(emb, allow_pickle=False)
        if injury:
            coords = emb.with_name(emb.name.replace(".emb.npy", ".umap.npy"))
            xy = np.load(coords, allow_pickle=False)
            obs["gt"] = obs["structure_condition"]
    if z.ndim != 2 or len(z) != len(obs) or not np.isfinite(z).all():
        raise ValueError(f"Check the embedding {emb}")
    if obs.isna().any().any() or (obs == "").any().any():
        raise ValueError(f"Missing labels for {emb}")
    if injury and (xy.shape != (len(obs), 2) or not np.isfinite(xy).all()):
        raise ValueError(f"Check heart injury coordinates for {emb}")
    return z, obs, xy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--methods", nargs="+", choices=SPATIAL + list(BASELINES), default=SPATIAL + list(BASELINES))
    p.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--jobs", type=int, default=12)
    args = p.parse_args()
    if len(set(args.methods)) < 2:
        p.error("Select at least two methods for across-method scaling. Use scib_wrapper.py for a single embedding.")
    from scib_wrapper import METRIC_ORDER, compute_integration_metrics

    args.out.mkdir(parents=True, exist_ok=True)
    blocks = {}
    for dataset in args.datasets:
        rows = []
        for method in args.methods:
            z, obs, _ = load(method, dataset)
            title = BASELINES.get(method, method)
            result = compute_integration_metrics(
                z, obs["gt"], obs["batch"], method=title, n_jobs=args.jobs,
                saved_clusters=obs["cluster"].to_numpy(),
                use_rapids=False,
            )
            rows.append(result.loc[title])
        table = pd.DataFrame(rows)
        table.index.name = "Method"
        table = table[METRIC_ORDER].astype(float)
        table.to_csv(args.out / (DATASETS[dataset] + ".raw.csv"))
        if not np.isfinite(table.values).all():
            raise ValueError(f"Check missing or nonfinite scores for {dataset}")
        table.loc[:, :] = MinMaxScaler().fit_transform(table)
        table["Bio conservation"] = table[METRIC_ORDER[:5]].mean(axis=1)
        table["Batch correction"] = table[METRIC_ORDER[5:9]].mean(axis=1)
        table["Over-correction prevention"] = table["OPS"]
        table["Total"] = .6 * table["Bio conservation"] + .3 * table["Batch correction"] + .1 * table["OPS"]
        table = table[METRIC_ORDER + SCORES]
        blocks[DATASETS[dataset]] = table[SCORES].copy()
        table.loc["Metric Type"] = result.loc["Metric Type"]
        table.to_csv(args.out / (DATASETS[dataset] + ".metric.csv"))
    blocks["Average"] = sum(blocks.values()) / len(blocks)
    summary = pd.concat(blocks, axis=1)
    summary.columns = [f"{key}\n#{score}" for key, score in summary.columns]
    summary.sort_values("Average\n#Total", ascending=False).to_csv(args.out / "summary.metric.csv")


if __name__ == "__main__":
    main()
