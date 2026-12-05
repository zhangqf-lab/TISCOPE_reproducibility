#!/bin/bash
#SBATCH --job-name=TISCOPE_INTE
#SBATCH --output=logs/tiscope_integration_%j.out
#SBATCH --error=logs/tiscope_integration_%j.err
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=512G
#SBATCH --partition=g8m768  # g8m192 or g8m768

python ./run_tiscope.py \
    --input_file /hdd1/ningweixi/spatial/novae/merged/top1000/adata_train.h5ad \
    --output_dir /hdd1/ningweixi/spatial/novae/merged/top1000/tiscope_integration_$(date +%Y%m%d) \
    --batch_size 4096

# python ./run_tiscope.py \
#     --input_file /hdd1/ningweixi/spatial/novae/merged/prob0.75_251031/adata_train.h5ad \
#     --output_dir /hdd1/ningweixi/spatial/novae/merged/prob0.75_251031/tiscope_integration_bs8192_$(date +%Y%m%d) \
#     --batch_size 8192