#!/bin/bash
#SBATCH --job-name=SAVE_UMAP
#SBATCH --output=logs/save_umap_%j.out
#SBATCH --error=logs/save_umap_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --partition=c256m4096

# python ./save_umap.py \
#     --input_file /hdd1/ningweixi/spatial/novae/merged/prob0.75_251031/tiscope_projection_20251101/adata_projection.h5ad \
#     --output_dir /hdd1/ningweixi/spatial/novae/merged/prob0.75_251031/tiscope_projection_20251101

# python ./save_umap.py \
#     --input_file /hdd1/ningweixi/spatial/novae/merged/prob0.75_251031/tiscope_integration_bs8192_20251101/adata.h5ad \
#     --output_dir /hdd1/ningweixi/spatial/novae/merged/prob0.75_251031/tiscope_integration_bs8192_20251101

# python ./save_umap.py \
#     --input_file /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251029/adata_projection.h5ad \
#     --output_dir /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251029

# python ./save_umap.py \
#     --input_file /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_cosmx_lc_20251103/adata_projection.h5ad \
#     --output_dir /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_cosmx_lc_20251103

python ./save_umap.py \
    --input_file /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_20251111/adata.h5ad \
    --output_dir /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_20251111