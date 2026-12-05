#!/bin/bash
#SBATCH --job-name=TISCOPE_INTE
#SBATCH --output=logs/tiscope_integration_%j.out
#SBATCH --error=logs/tiscope_integration_%j.err
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --partition=g8m768  # g8m192 or g8m768

python ./run_tiscope_masked.py \
    --input_file /hdd1/ningweixi/spatial/novae/merged/top100/adata_train.h5ad \
    --output_dir /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_$(date +%Y%m%d) \
    --batch_features_file /hdd1/ningweixi/spatial/novae/merged/dset_genes.json \
    --graph_cache_path /hdd1/ningweixi/spatial/novae/merged/full/train_combined_graph.npz \
    --batch_size 4096