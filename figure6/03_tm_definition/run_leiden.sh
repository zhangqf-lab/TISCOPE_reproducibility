#!/bin/bash
#SBATCH --job-name=LEIDEN
#SBATCH --output=logs/leiden_%j.out
#SBATCH --error=logs/leiden_%j.err
#SBATCH --cpus-per-task=32
#SBATCH --mem=512G
#SBATCH --partition=c256m4096


# python ./run_leiden.py \
#     --input_anndata /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_cosmx_lc_20251103/adata_projection.h5ad \
#     --output_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_cosmx_lc_20251103/leiden_0.1.txt \
#     --resolution 0.1


# python ./run_leiden.py \
#     --input_anndata /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_cosmx_lc_20251103/adata_projection.h5ad \
#     --output_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_cosmx_lc_20251103/leiden_0.3.txt \
#     --resolution 0.3


# python ./run_leiden.py \
#     --input_anndata /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_cosmx_lc_20251103/adata_projection.h5ad \
#     --output_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_cosmx_lc_20251103/leiden_0.5.txt \
#     --resolution 0.5


# python ./run_leiden.py \
#     --input_anndata /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_cosmx_lc_20251103/adata_projection.h5ad \
#     --output_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_cosmx_lc_20251103/leiden_0.3.txt \
#     --resolution 0.7


# python ./run_leiden.py \
#     --input_anndata /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_cosmx_lc_20251103/adata_projection.h5ad \
#     --output_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_cosmx_lc_20251103/leiden_0.5.txt \
#     --resolution 1.0


# python ./run_leiden.py \
#     --input_anndata /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_20251111/adata.h5ad \
#     --output_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_20251111/leiden_0.1.txt \
#     --resolution 0.1

# for res in 0.1 0.3 0.5 0.7 1.0; do
#     python ./run_leiden.py \
#         --input_anndata /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251111/adata_projection.h5ad \
#         --output_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251111/leiden_${res}.txt \
#         --resolution ${res}
# done

# for res in 0.1 0.3 0.5 0.7 1.0; do
#     python ./run_leiden.py \
#         --input_anndata /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_BBKNNpc15k10_20251112/adata_projection.h5ad \
#         --output_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_BBKNNpc15k10_20251112/leiden_${res}.txt \
#         --resolution ${res}
# done

# for res in 0.1 0.3 0.5 0.7 1.0 1.5 2.0; do
#     python ./run_leiden.py \
#         --input_anndata /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114_cosmx_lc/adata_projection.h5ad \
#         --output_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114_cosmx_lc/leiden_${res}.txt \
#         --resolution ${res}
# done

# for res in 0.1 0.3 0.5 0.7 1.0 1.5 2.0; do
#     python ./run_leiden.py \
#         --input_anndata /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114/adata_projection.h5ad \
#         --output_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114/leiden_${res}.txt \
#         --resolution ${res}
# done

for res in 1.0 1.1 1.2 1.3 1.4; do
    python ./run_leiden.py \
        --input_anndata /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251217_cosmx_lc/adata_projection.h5ad \
        --output_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251217_cosmx_lc/leiden_${res}.txt \
        --resolution ${res}
done