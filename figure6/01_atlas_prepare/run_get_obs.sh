#!/bin/bash
#SBATCH --job-name=GET_OBS
#SBATCH --output=logs/get_obs_%j.out
#SBATCH --error=logs/get_obs_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --partition=c256m4096

# python ./get_obs.py \
#     --input_file  /hdd1/ningweixi/spatial/novae/merged/top100/adata_train.h5ad \
#     --output_file /hdd1/ningweixi/spatial/novae/merged/top100/obs_train.txt

# python ./get_obs.py \
#     --input_file  /hdd1/ningweixi/spatial/novae/merged/top100/adata_infer.h5ad \
#     --output_file /hdd1/ningweixi/spatial/novae/merged/top100/obs_infer.txt

# python ./get_obs.py \
#     --input_file  /hdd1/ningweixi/spatial/novae/merged/prob0.75/adata_train.h5ad \
#     --output_file /hdd1/ningweixi/spatial/novae/merged/prob0.75/obs_train.txt

python ./get_obs.py \
    --input_file  /hdd1/ningweixi/spatial/novae/merged/top100/adata_cosmx_lc.h5ad \
    --output_file /hdd1/ningweixi/spatial/novae/merged/top100/obs_cosmx_lc.txt