#!/bin/bash
#SBATCH --job-name=TISCOPE_MAKE_GRAPH
#SBATCH --output=logs/tiscope_make_graph_%j.out
#SBATCH --error=logs/tiscope_make_graph_%j.err
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --partition=c256m4096  # g8m192 or g8m768

python ./run_tiscope_make_graph.py \
    --input_file            /hdd1/ningweixi/spatial/novae/merged/full/adata_train.h5ad \
    --batch_features_file   /hdd1/ningweixi/spatial/novae/merged/dset_genes.json \
    --graph_cache_path      /hdd1/ningweixi/spatial/novae/merged/full/train_combined_graph.npz