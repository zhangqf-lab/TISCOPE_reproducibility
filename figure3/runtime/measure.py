"""Retime a chosen method. Keep fresh runs separate from the archived timings."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import scanpy as sc
from scipy.sparse import csr_matrix

GP = "../../../data/nichecompass"


def read_data(file):
    a = sc.read_h5ad(file)
    a.X = csr_matrix(a.X, dtype="float32")
    a.obs["batch"] = a.obs["batch"].astype("category")
    return a


def measure(dataset, method):
    if dataset == "scale":
        ref = read_data("splits/block_5.h5ad")
        queries = [read_data(f"splits/block_{i}.h5ad") for i in range(5)]
    else:
        folder = Path("../projection/results") / dataset / "preprocess"
        ref = read_data(folder / "adata_ref.h5ad")
        queries = [read_data(folder / "adata_query.h5ad")]
    out = Path("results") / dataset / method
    out.mkdir(parents=True, exist_ok=True)
    if method == "tiscope":
        from tiscope import TISCOPE_integration, TISCOPE_projection

        ref = TISCOPE_integration(ref, outdir=str(out))
        times = []
        for i, query in enumerate(queries):
            start = perf_counter()
            ref = TISCOPE_projection(query, ref, model_path=str(out), outdir=str(out),
                                     outfile=f"projection_{i}.h5ad")
            times.append(perf_counter() - start)
    else:
        from use_nichecompass import test_nichecompass_integrate, test_nichecompass_mapping

        test_nichecompass_integrate(ref, "batch", "batch", str(out), GP, False)
        times = test_nichecompass_mapping(adata_query_list=queries, slide_key="batch",
                                          batch_key="batch", indir=GP,
                                          model_dir=str(out / "sample_integration/run/model"))
    assert len(queries) == len(times)
    if dataset == "scale":
        filename = f"scalability/mapping_times_{method}.txt"
    else:
        filename = f"ab_ad/{dataset}_{method}_mapping_times.txt"
    dest = Path("results") / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["nsamp", "time"] if dataset == "scale" else ["time"])
        for q, elapsed in zip(queries, times):
            writer.writerow([q.n_obs, elapsed] if dataset == "scale" else [elapsed])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["tiscope", "nichecompass"])
    parser.add_argument("dataset", choices=["AB", "AD", "scale"])
    args = parser.parse_args()
    measure(args.dataset, args.method)
