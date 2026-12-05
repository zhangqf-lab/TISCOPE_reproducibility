#!/bin/bash
#SBATCH --job-name=GET_GENES
#SBATCH --output=logs/get_genes_%j.out
#SBATCH --error=logs/get_genes_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --partition=c256m4096

python ./get_genes.py \
    --input_file  /hdd1/ningweixi/spatial/novae/merged/full/./adata_w_cosmx_lc.h5ad \
    --output_file /hdd1/ningweixi/spatial/novae/merged/full/./genes_w_cosmx_lc.txt