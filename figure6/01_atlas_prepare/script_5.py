import scanpy as sc
import os
import logging
import scipy.sparse as sp


def main():
    # logger = logging.getLogger(__name__)
    # logging.basicConfig(level=logging.INFO)
    # logger.info("Reading main dataset...")
    # adata = sc.read_h5ad("/hdd1/ningweixi/spatial/novae/merged/full/adata.h5ad")
    # logger.info("Reading lung cancer dataset...")
    # adata_lc = sc.read_h5ad("/hdd1/ningweixi/spatial/cosmx_lung_cancer/adata.h5ad")
    # del adata.obs
    # del adata_lc.obs
    # logger.info("Combining datasets...")
    # adata_combined = sc.concat([adata, adata_lc], join="outer", fill_value=0)
    # logger.info("Saving combined dataset...")
    # adata_combined.write_h5ad("/hdd1/ningweixi/spatial/novae/merged/full/adata_w_cosmx_lc.h5ad")
    
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)
    logger.info("Reading combined dataset...")
    adata = sc.read_h5ad("/hdd1/ningweixi/spatial/novae/merged/full/adata_w_cosmx_lc.h5ad")
    X = adata.X
    logger.info(f"saving X matrix of shape {X.shape}...")
    sp.save_npz("/hdd1/ningweixi/spatial/novae/merged/full/adata_w_cosmx_lc_X.npz", X)
    logger.info("Done.")
    logger.info("Saving obs_names...")
    with open("/hdd1/ningweixi/spatial/novae/merged/full/adata_w_cosmx_lc_obs_names.txt", "w") as f:
        for name in adata.obs_names:
            f.write(f"{name}\n")
    logger.info("Done.")


if __name__ == "__main__":
    main()
