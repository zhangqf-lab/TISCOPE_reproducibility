"""Combine per-method summaries for one dataset and perturbation sweep."""
import argparse

import pandas as pd

from config import RUN_SOURCES, get_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["sagittal3", "heart_merfish"])
    parser.add_argument("--experiment", required=True, choices=["deformation", "partial"])
    args = parser.parse_args()
    folder = get_dataset(args.dataset)["results_dir"] / args.experiment
    param = "noise_scale" if args.experiment == "deformation" else "overlay_ratio"
    metrics = ["accuracy", "f1_macro", "f1_micro", "ARI", "NMI"]
    columns = [param, "method"] + [f"{m}_{group}" for group in ("all", "shared") for m in metrics]
    frames = []
    for source, config in RUN_SOURCES.items():
        path = folder / config["summary_path"]
        if source == "nichecompass" and not path.is_file():
            print("No NicheCompass summary found. Including TISCOPE only.")
            continue
        frame = pd.read_csv(path)
        frame["method"] = "nc" if source == "nichecompass" else source
        frames.append(frame[columns])
    combined = pd.concat(frames, ignore_index=True).sort_values(["method", param])
    out = folder / "metrics" / "combined_metrics.csv"
    combined.to_csv(out, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
