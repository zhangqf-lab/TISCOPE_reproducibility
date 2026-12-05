#!/bin/bash
#SBATCH --job-name=MAKE_SHELL
#SBATCH --output=logs/make_shell_%j.out
#SBATCH --error=logs/make_shell_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --partition=c256m4096


python ./make_adata_shell.py \
    --input_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114/adata_projection.h5ad \
    --leiden_files /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114/leiden_0.1.txt \
                   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114/leiden_0.3.txt \
                   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114/leiden_0.5.txt \
                   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114/leiden_0.7.txt \
                   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114/leiden_1.0.txt \
                   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114/leiden_1.5.txt \
                   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114/leiden_2.0.txt \
    --output_file  /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114/adata_shell.h5ad
tar czvf /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114/adata_shell.h5ad.tar.gz \
    -C /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114/ adata_shell.h5ad


# python ./make_adata_shell.py \
#     --input_file   /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114_cosmx_lc/adata_projection.h5ad \
#     --leiden_files /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114_cosmx_lc/leiden_0.1.txt \
#                    /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114_cosmx_lc/leiden_0.3.txt \
#                    /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114_cosmx_lc/leiden_0.5.txt \
#                    /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114_cosmx_lc/leiden_0.7.txt \
#                    /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114_cosmx_lc/leiden_1.0.txt \
#                    /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114_cosmx_lc/leiden_1.5.txt \
#                    /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114_cosmx_lc/leiden_2.0.txt \
#     --output_file  /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114_cosmx_lc/adata_shell.h5ad
# tar czvf /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114_cosmx_lc/adata_shell.h5ad.tar.gz \
#     -C /hdd1/ningweixi/spatial/novae/merged/top100/tiscope_projection_20251114_cosmx_lc/ adata_shell.h5ad