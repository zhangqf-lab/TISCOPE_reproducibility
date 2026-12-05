#!/bin/bash
#SBATCH --job-name=SUBSET_BY_OBS
#SBATCH --output=logs/subset_by_obs_%j.out
#SBATCH --error=logs/subset_by_obs_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --partition=c256m4096


python ./subset_by_obs.py \
    --input_file  /hdd1/ningweixi/spatial/novae/merged/full/adata.h5ad \
    --obs_file    /hdd1/ningweixi/spatial/novae/merged/top100/obs_train.txt \
    --output_file /hdd1/ningweixi/spatial/novae/merged/full/adata_train.h5ad

python ./subset_by_obs.py \
    --input_file  /hdd1/ningweixi/spatial/novae/merged/full/adata.h5ad \
    --obs_file    /hdd1/ningweixi/spatial/novae/merged/top100/obs_infer.txt \
    --output_file /hdd1/ningweixi/spatial/novae/merged/full/adata_infer.h5ad