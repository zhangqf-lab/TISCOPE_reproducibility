"""Export per-dataset scores, the summary and alternative weighting schemes."""
import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[3] / "data" / "figure2" / "metrics"
DATASETS = ["AB", "AD", "heart", "mouse_brain_RS", "mouse_brain_tech2"]


def weight_sensitivity(summary):
    rows = []
    for name in DATASETS + ["Average"]:
        block = summary.filter(like=f"{name}\n#").copy()
        block.columns = [col.split("\n#")[1] for col in block]
        bio = block["Bio conservation"]
        batch = block["Batch correction"]
        ops = block["Over-correction prevention"]
        rows.append(pd.DataFrame({
            "Dataset": name, "Method": summary["Method"], "Total": block["Total"],
            "Equal weights": (bio + batch + ops) / 3,
            "Without OPS": 0.6 * bio + 0.4 * batch,
        }))
    return pd.concat(rows, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived", action="store_true", help="Read the supplied study scores")
    args = parser.parse_args()
    folder = ARCHIVE if args.archived else HERE / "results"
    scope = "archived" if args.archived else "rerun"
    out = HERE / f"integration_metrics_{scope}.xlsx"
    summary = pd.read_csv(folder / "summary.metric.csv")
    sensitivity = weight_sensitivity(summary)
    summary.columns = [c.replace("\n#", " ").strip() for c in summary.columns]
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for ds in DATASETS:
            table = pd.read_csv(folder / f"{ds}.metric.csv")
            table.to_excel(writer, sheet_name=ds, index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)
        sensitivity.to_excel(writer, sheet_name="weight_sensitivity", index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
