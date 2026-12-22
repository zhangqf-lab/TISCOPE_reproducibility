#!/usr/bin/env bash
# Run from this directory. Input cohorts and a cleaned NSCLC query must be supplied.
set -euo pipefail
D=../../../data/figure6
EXT=../../../data/external/figure6
R=../results
mkdir -p "$R/full" "$R/panel" "$R/model" "$R/projected" "$R/final"
case "$1" in
  prepare)
    python merge_adata.py --output_file "$R/full/adata.h5ad"
    python align_genes.py --input_file "$R/full/adata.h5ad" --genes_file "$D/genes.txt" --output_file "$R/panel/adata.h5ad"
    python split_train_infer.py --input_anndata "$R/panel/adata.h5ad" --output_dir "$R/panel"
    python align_genes.py --input_file "$EXT/NSCLC.h5ad" --genes_file "$D/genes.txt" --output_file "$R/panel/nsclc.h5ad"
    python get_obs.py --input_file "$R/panel/adata_train.h5ad" --output_file "$R/panel/reference_ids.txt"
    python subset_by_obs.py --input_file "$R/full/adata.h5ad" --obs_file "$R/panel/reference_ids.txt" --output_file "$R/full/adata_train.h5ad"
    ;;
  graph)
    python run_tiscope_make_graph.py --input_file "$R/full/adata_train.h5ad" \
      --batch_features_file "$D/dset_genes.json" --graph_cache_path "$R/graph.npz"
    ;;
  train)
    test -f "$R/graph.npz"
    python run_tiscope_masked.py --input_file "$R/panel/adata_train.h5ad" \
      --batch_features_file "$D/dset_genes.json" --graph_cache_path "$R/graph.npz" \
      --output_dir "$R/model" --batch_size 4096
    ;;
  project)
    python run_tiscope_proj.py --model_dir "$R/model" --ref_file "$R/model/adata.h5ad" \
      --batch_key dataset --query_file "$R/panel/adata_infer.h5ad" --output_dir "$R/projected"
    python run_tiscope_proj.py --model_dir "$R/model" --ref_file "$R/projected/adata_projection.h5ad" \
      --batch_key slide_id --query_file "$R/panel/nsclc.h5ad" --output_dir "$R/final"
    ;;
  cluster)
    python run_leiden.py --input_anndata "$R/final/adata_projection.h5ad" \
      --resolution 1.5 --output_file "$R/leiden_1.5.txt"
    ;;
  *) echo "Select prepare, graph, train, project or cluster" >&2; exit 2 ;;
esac
