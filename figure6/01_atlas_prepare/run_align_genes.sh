#!/bin/bash
#SBATCH --job-name=ALIGN_GENES
#SBATCH --output=logs/align_genes_%j.out
#SBATCH --error=logs/align_genes_%j.err
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --partition=c256m4096


# python ./align_genes.py \
#     --input_file  /hdd1/ningweixi/spatial/novae/merged/full/adata_train.h5ad \
#     --genes_file  /hdd1/ningweixi/spatial/novae/merged/top100/genes.txt \
#     --output_file /hdd1/ningweixi/spatial/novae/merged/top100/adata_train.h5ad

# python ./align_genes.py \
#     --input_file  /hdd1/ningweixi/spatial/novae/merged/full/adata_infer.h5ad \
#     --genes_file  /hdd1/ningweixi/spatial/novae/merged/top100/genes.txt \
#     --output_file /hdd1/ningweixi/spatial/novae/merged/top100/adata_infer.h5ad

python ./align_genes.py \
    --input_file  /hdd1/ningweixi/spatial/cosmx_lung_cancer/adata.h5ad \
    --genes_file  /hdd1/ningweixi/spatial/novae/merged/top100/genes.txt \
    --output_file /hdd1/ningweixi/spatial/novae/merged/top100/adata_cosmx_lc.h5ad