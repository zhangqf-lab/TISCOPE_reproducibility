"""Split the mouse spatiotemporal atlas into non-overlapping reference/query chunks.

Migrated from SPACEX-main/scalability_test_unified/data.ipynb (cells 2-9), which
produced the split used by the final 20250908 scalability run (2026-11-27).

50 mouse_id x slide_id batches are shuffled and grouped as 1/2/4/8/16/19 batches;
each group is saved as one h5ad. The 19-batch group (1,634,621 cells) is the
reference; the other five (101,192 / 161,503 / 360,511 / 592,496 / 1,380,620
cells) are mapped onto it in increasing order.

Note: the original shuffle was unseeded; the saved h5ad files listed above are
the ground-truth record of the split actually used.
"""

import argparse

import numpy as np
import scanpy as sc

INPUT_PATH = "../../../data/figure3/adata_4230943.h5ad"
OUTPUT_DIR = "./splits"
# 1 + 2 + 4 + 8 + 16 + 19 = 50 batches
GROUP_SIZES = [1, 2, 4, 8, 16, 19]


def main(args):
    from pathlib import Path
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    ad = sc.read_h5ad(args.input_path)
    ad.obs["batch"] = ad.obs["mouse_id"].astype(str) + "_" + ad.obs["slide_id"].astype(str)

    batch_list = ad.obs["batch"].unique().tolist()
    assert sum(GROUP_SIZES) == len(batch_list), "group sizes must cover all batches"

    if args.seed is not None:
        np.random.seed(args.seed)
    if args.seed is None:
        import json
        lookup = Path("../../../data/figure3/split_batches.json")
        groups = json.loads(lookup.read_text())
        ordered = [batch for group in groups for batch in group]
        assert sorted(ordered) == sorted(batch_list)
        batch_list = ordered
    else:
        np.random.shuffle(batch_list)

    groups, start = [], 0
    for size in GROUP_SIZES:
        groups.append(batch_list[start : start + size])
        start += size

    vc = ad.obs["batch"].value_counts()
    for j, group in enumerate(groups):
        sub = ad[ad.obs["batch"].isin(group)]
        print(f"{len(group):2d} batches -> {sub.n_obs} cells")
        sub.write_h5ad(f"{args.output_dir}/block_{j}.h5ad")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", default=INPUT_PATH)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Original run was unseeded; set only for a fresh re-split.",
    )
    main(parser.parse_args())
