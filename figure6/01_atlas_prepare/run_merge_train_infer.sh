#!/bin/bash
#SBATCH --job-name=MERGE_TRAIN_INFER
#SBATCH --output=logs/merge_train_infer_%j.out
#SBATCH --error=logs/merge_train_infer_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=512G
#SBATCH --partition=c256m4096

python ./merge_train_infer.py \
    --data_dir /hdd1/ningweixi/spatial/novae/merged/top100