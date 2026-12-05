#!/bin/bash
#SBATCH --job-name=TISCOPE_PROJ
#SBATCH --output=logs/tiscope_projection_%j.out
#SBATCH --error=logs/tiscope_projection_%j.err
#SBATCH --cpus-per-task=32
#SBATCH --mem=512G
#SBATCH --partition=c256m4096

# python ./run_tiscope_proj.py \
#     --model_dir  /hdd1/ningweixi/spatial/novae/merged/prob0.75_251031/tiscope_integration_bs8192_20251101 \
#     --ref_file   /hdd1/ningweixi/spatial/novae/merged/prob0.75_251031/tiscope_integration_bs8192_20251101/adata.h5ad \
#     --query_file /hdd1/ningweixi/spatial/novae/merged/prob0.75_251031/adata_infer.h5ad \
#     --output_dir /hdd1/ningweixi/spatial/novae/merged/prob0.75_251031/tiscope_projection_$(date +%Y%m%d)


# python ./run_tiscope_proj.py \
#     --model_dir  /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_20251027 \
#     --ref_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251029/adata_projection.h5ad \
#     --query_file /hdd1/ningweixi/spatial/novae/merged/top100/adata_cosmx_lc.h5ad \
#     --output_dir /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_cosmx_lc_$(date +%Y%m%d)


# python ./run_tiscope_proj.py \
#     --model_dir  /hdd1/ningweixi/spatial/novae/merged/prob0.75/tiscope_integration_20251029 \
#     --ref_file   /hdd1/ningweixi/spatial/novae/merged/prob0.75/tiscope_integration_20251029/adata.h5ad \
#     --query_file /hdd1/ningweixi/spatial/novae/merged/prob0.75/adata_infer.h5ad \
#     --output_dir /hdd1/ningweixi/spatial/novae/merged/prob0.75/tiscope_projection_$(date +%Y%m%d)


# python ./run_tiscope_proj.py \
#     --model_dir  /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_20251110 \
#     --ref_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_20251110/adata.h5ad \
#     --query_file /hdd1/ningweixi/spatial/novae/merged/top100/adata_infer.h5ad \
#     --output_dir /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251110

# python ./run_tiscope_proj.py \
#     --model_dir  /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_20251110 \
#     --ref_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251110/adata_projection.h5ad \
#     --query_file /hdd1/ningweixi/spatial/novae/merged/top100/adata_cosmx_lc.h5ad \
#     --output_dir /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_cosmx_lc_20251110


# python ./run_tiscope_proj.py \
#     --model_dir  /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_20251111 \
#     --ref_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_20251111/adata.h5ad \
#     --query_file /hdd1/ningweixi/spatial/novae/merged/top100/adata_infer.h5ad \
#     --output_dir /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251111


# python ./run_tiscope_proj.py \
#     --model_dir  /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_BBKNNpc15k10_20251112 \
#     --ref_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_BBKNNpc15k10_20251112/adata.h5ad \
#     --query_file /hdd1/ningweixi/spatial/novae/merged/top100/adata_infer.h5ad \
#     --output_dir /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_BBKNNpc15k10_20251112


# python ./run_tiscope_proj.py \
#     --model_dir  /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_20251111 \
#     --ref_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251111/adata_projection.h5ad \
#     --query_file /hdd1/ningweixi/spatial/novae/merged/top100/adata_cosmx_lc.h5ad \
#     --output_dir /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251111_cosmx_lc

# python ./run_tiscope_proj.py \
#     --model_dir  /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_BBKNNpc15k10_20251112 \
#     --ref_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_BBKNNpc15k10_20251112/adata_projection.h5ad \
#     --query_file /hdd1/ningweixi/spatial/novae/merged/top100/adata_cosmx_lc.h5ad \
#     --output_dir /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_BBKNNpc15k10_20251112_cosmx_lc


# python ./run_tiscope_proj.py \
#     --model_dir  /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_20251114 \
#     --ref_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_20251114/adata.h5ad \
#     --query_file /hdd1/ningweixi/spatial/novae/merged/top100/adata_infer.h5ad \
#     --output_dir /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114


# python ./run_tiscope_proj.py \
#     --model_dir  /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_20251114 \
#     --ref_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114/adata_projection.h5ad \
#     --query_file /hdd1/ningweixi/spatial/novae/merged/top100/adata_cosmx_lc.h5ad \
#     --output_dir /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114_cosmx_lc


python ./run_tiscope_proj.py \
    --model_dir  /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_integration_masked_20251114 \
    --ref_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114/adata_projection.h5ad \
    --batch_key  slide_id \
    --query_file /hdd1/ningweixi/spatial/novae/merged/top100/adata_cosmx_lc_slide_id_corrected.h5ad \
    --output_dir /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251217_cosmx_lc

