#!/bin/bash
#SBATCH --job-name=SPLIT
#SBATCH --output=logs/split_%j.out
#SBATCH --error=logs/split_%j.err
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --partition=c256m4096

python ./split_train_infer.py \
    --input_anndata /hdd1/ningweixi/spatial/novae/merged/full/adata.h5ad \
    --output_dir /hdd1/ningweixi/spatial/novae/merged/full