#!/bin/bash
#SBATCH --job-name=GET_TOP_GENES
#SBATCH --output=logs/get_top_genes_%j.out
#SBATCH --error=logs/get_top_genes_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=c256m4096

python ./get_top_genes.py \
    --output_file /hdd1/ningweixi/spatial/novae/merged/top100/genes.txt \
    --top_cutoff 100