#!/bin/bash
#SBATCH --job-name=LOUVAIN
#SBATCH --output=logs/louvain_%j.out
#SBATCH --error=logs/louvain_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=512G
#SBATCH --partition=c256m4096

python ./run_louvain.py \
    --input_anndata /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_20251027/adata.h5ad \
    --output_file /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_20251027/louvain.txt