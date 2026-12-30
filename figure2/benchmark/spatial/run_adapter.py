"""Run a spatial baseline in its own environment, with the same export as TISCOPE."""
import argparse
import json
import os
import sys

from benchmark import DATASETS, launch


def model(data, name, params, output, args):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if method == "STAligner":
        from staligner_adapter import run_staligner as train
    elif method == "CellCharter":
        from cellcharter_adapter import run_cellcharter as train
    else:
        from banksy_adapter import run_banksy as train
    data.X = data.layers["counts"].copy()
    opts = json.loads(args.method_kwargs or "{}")
    if name == "RS":
        opts.setdefault("hvgs", "predefined" if "highly_variable" in data.var else 2000)
    # The injury loader has already applied the predefined HVG mask.
    if name == "Liulab_heart" and "highly_variable" in data.var:
        data.var["highly_variable"] = True
    original = data.obs_names.copy()
    observed = train(data, outdir=None, **opts)
    if not observed.obs_names.is_unique or not original.isin(observed.obs_names).all():
        raise ValueError("The baseline did not preserve cell identifiers")
    key = method + "_latent" + ("_harmony" if method == "BANKSY" else "")
    data.obsm["X_embed"] = observed[original].obsm[key].copy()
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("method", choices=["BANKSY", "CellCharter", "STAligner"])
    selected, other = parser.parse_known_args()
    method = selected.method
    sys.argv = [sys.argv[0]] + other
    params = {key: {} for key in DATASETS}
    params["heart"]["data_path"] = "{inputs}/overall_heart_counts_merfish.h5ad"
    raise SystemExit(launch(method, "leiden", params, model))
