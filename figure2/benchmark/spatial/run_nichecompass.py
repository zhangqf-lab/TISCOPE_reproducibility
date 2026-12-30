"""Run NicheCompass on a selection of spatial integration datasets."""
from __future__ import annotations

import json
import time
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

from benchmark import BATCH_KEY, COUNTS_KEY, SPATIAL_KEY, _to_csr, call_with_supported, launch, log


ADJ_KEY = "spatial_connectivities"
LATENT_KEY = "nichecompass_latent"

PARAMS = {
    # species / resolution / edge_batch_size 取自对应 notebook
    "AB": dict(species="mouse", resolution=0.18, edge_batch_size=4096, n_svg=None),
    "AD": dict(species="mouse", resolution=0.05, edge_batch_size=4096, n_svg=None),
    "RS": dict(species="mouse", resolution=0.10, edge_batch_size=2048, n_svg=3000,
               min_cell_gene_thresh_ratio=0.005),
    "tech2": dict(species="mouse", resolution=0.25, edge_batch_size=4096, n_svg=None),
    # heart 是 human，且必须读带 counts 的版本
    "heart": dict(species="human", resolution=0.208, edge_batch_size=4096, n_svg=None,
                     data_path="{inputs}/overall_heart_counts_merfish.h5ad"),
    "Liulab_heart": dict(species="mouse", resolution=0.20, edge_batch_size=4096,
                            n_svg=None),
}

# 6 个 notebook 完全一致的模型/训练超参，故不放进 PARAMS
MODEL_KWARGS = dict(
    counts_key=COUNTS_KEY,
    adj_key=ADJ_KEY,
    cat_covariates_keys=[BATCH_KEY],
    cat_covariates_embeds_injection=["gene_expr_decoder"],
    cat_covariates_embeds_nums=[3],
    cat_covariates_no_edges=[True],
    conv_layer_encoder="gatv2conv",
    active_gp_thresh_ratio=0.01,
    latent_key=LATENT_KEY,
)
TRAIN_KWARGS = dict(
    n_epochs=400,
    n_epochs_all_gps=25,
    lr=0.001,
    lambda_edge_recon=500000.0,
    lambda_gene_expr_recon=300.0,
    lambda_l1_masked=0.0,
    n_sampled_neighbors=4,
    use_cuda_if_available=True,
    verbose=False,
)


def build_disconnected_graph(adata: ad.AnnData, name: str, n_neighs: int = 4) -> None:
    """按切片分开建图，再按细胞位置拼回全局块对角矩阵。

    比 notebook 里的 hstack 写法更稳：不要求细胞在 adata 中按切片连续排列。
    """
    import squidpy as sq

    xy = np.asarray(adata.obsm[SPATIAL_KEY], dtype=np.float32)
    batch = adata.obs[BATCH_KEY].astype(str).to_numpy()
    n = adata.n_obs

    rows, cols, vals = [], [], []
    for b in dict.fromkeys(batch):
        pos = np.where(batch == b)[0]
        sub = ad.AnnData(
            X=sp.csr_matrix((len(pos), 1), dtype=np.float32),
            obs=pd.DataFrame(index=[str(i) for i in range(len(pos))]),
        )
        sub.obsm[SPATIAL_KEY] = xy[pos]
        sq.gr.spatial_neighbors(sub, coord_type="generic",
                                spatial_key=SPATIAL_KEY, n_neighs=n_neighs)
        A = sub.obsp["spatial_connectivities"].tocoo()
        rows.append(pos[A.row])
        cols.append(pos[A.col])
        vals.append(A.data.astype(np.float32))

    A = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    ).tocsr()
    adata.obsp[ADJ_KEY] = A.maximum(A.T)          # 对称化
    log(f"  [{name}] 空间图：{len(set(batch))} 个连通块，{adata.obsp[ADJ_KEY].nnz} 条边")


def select_svgs(adata: ad.AnnData, name: str, n_svg: int, ratio: float) -> ad.AnnData:
    """按 Moran's I 取前 n_svg 个空间高变基因（只有 RS 的 notebook 这么做）。"""
    import squidpy as sq

    min_cells = int(adata.n_obs * ratio)
    log(f"  [{name}] 基因过滤 min_cells={min_cells} -> 前 {n_svg} 个 SVG")
    sc.pp.filter_genes(adata, min_cells=min_cells)

    t = time.time()
    sq.gr.spatial_autocorr(adata, mode="moran", genes=adata.var_names)
    svg = adata.uns["moranI"].index[:n_svg].tolist()
    adata = adata[:, adata.var_names.isin(svg)].copy()
    log(f"  [{name}] Moran's I 完成（{time.time() - t:.0f}s），保留 {adata.n_vars} genes")
    return adata


def _gp_files(gp_root: Path) -> dict:
    return {
        "omnipath": str(gp_root / "gene_programs" / "omnipath_lr_network.csv"),
        "nichenet_lr":
            str(gp_root / "gene_programs" / "nichenet_lr_network_v2_{species}.csv"),
        "nichenet_matrix":
            str(gp_root / "gene_programs" / "nichenet_ligand_target_matrix_v2_{species}.csv"),
        "mebocost_dir": str(gp_root / "gene_programs" / "metabolite_enzyme_sensor_gps"),
        "orthologs": str(gp_root / "gene_annotations" / "human_mouse_gene_orthologs.csv"),
    }


def build_gp_dict(species: str, gp_root: Path, cache_dir: Path, force: bool = False
                  ) -> dict:
    """返回 combined_gp_dict。按物种缓存到 pickle —— 抽取要好几分钟，重跑不该重算。"""
    import pickle

    cache = cache_dir / f"gp_{species}.pkl"
    if cache.exists() and not force:
        with open(cache, "rb") as f:
            gp_dict = pickle.load(f)
        log(f"  GP 字典来自缓存 {cache.name}（{len(gp_dict)} 个 gene program）")
        return gp_dict

    from nichecompass.utils import (
        extract_gp_dict_from_mebocost_ms_interactions,
        extract_gp_dict_from_nichenet_lrt_interactions,
        extract_gp_dict_from_omnipath_lr_interactions,
        filter_and_combine_gp_dict_gps_v2,
    )

    files = _gp_files(gp_root)
    missing = [v for k, v in files.items()
               if not k.endswith("_dir") and not Path(v.format(species=species)).exists()]
    if missing:
        raise FileNotFoundError(
            "GP 参考文件缺失，请检查 --gp-root：\n  " + "\n  ".join(missing)
        )

    log(f"  抽取 GP 字典（species={species}，首次运行较慢）…")
    omnipath = call_with_supported(
        extract_gp_dict_from_omnipath_lr_interactions,
        species=species, load_from_disk=True, save_to_disk=False,
        lr_network_file_path=files["omnipath"],
        gene_orthologs_mapping_file_path=files["orthologs"],
        plot_gp_gene_count_distributions=False,
    )
    nichenet = call_with_supported(
        extract_gp_dict_from_nichenet_lrt_interactions,
        species=species, version="v2", keep_target_genes_ratio=1.0,
        max_n_target_genes_per_gp=250, load_from_disk=True, save_to_disk=False,
        lr_network_file_path=files["nichenet_lr"].format(species=species),
        ligand_target_matrix_file_path=files["nichenet_matrix"].format(species=species),
        gene_orthologs_mapping_file_path=files["orthologs"],
        plot_gp_gene_count_distributions=False,
    )
    mebocost = call_with_supported(
        extract_gp_dict_from_mebocost_ms_interactions,
        dir_path=files["mebocost_dir"], species=species,
        plot_gp_gene_count_distributions=False,
    )

    gp_dict = filter_and_combine_gp_dict_gps_v2(
        [omnipath, nichenet, mebocost], verbose=True
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(gp_dict, f)
    log(f"  GP 字典：{len(gp_dict)} 个 gene program，已缓存到 {cache}")
    return gp_dict


def run_method(adata, name, p, outdir: Path, args):
    from nichecompass.models import NicheCompass
    from nichecompass.utils import add_gps_from_gp_dict_to_adata

    outdir.mkdir(parents=True, exist_ok=True)

    # 1) counts 必须是 float32 csr
    if COUNTS_KEY not in adata.layers:
        raise KeyError(f"{name}: 缺少 layers['{COUNTS_KEY}']，NicheCompass 需要原始计数")
    adata.layers[COUNTS_KEY] = _to_csr(adata.layers[COUNTS_KEY])

    # 2) 先建图，再做基因筛选 —— 与 notebook 顺序一致
    build_disconnected_graph(adata, name)

    # 3) 只有 RS 走 Moran's I 选基因
    if p.get("n_svg"):
        adata = select_svgs(adata, name, int(p["n_svg"]),
                            float(p.get("min_cell_gene_thresh_ratio", 0.005)))

    # 4) GP 字典 + 挂到 adata
    gp_dict = build_gp_dict(p["species"], Path(args.gp_root), Path(args.gp_cache),
                            force=args.refresh_gp)
    add_gps_from_gp_dict_to_adata(
        gp_dict=gp_dict, adata=adata,
        gp_targets_mask_key="nichecompass_gp_targets",
        gp_targets_categories_mask_key="nichecompass_gp_targets_categories",
        gp_sources_mask_key="nichecompass_gp_sources",
        gp_sources_categories_mask_key="nichecompass_gp_sources_categories",
        gp_names_key="nichecompass_gp_names",
        min_genes_per_gp=2, min_source_genes_per_gp=1, min_target_genes_per_gp=1,
    )
    n_active = len(adata.uns.get("nichecompass_active_gp_names", []))
    log(f"  [{name}] 活跃 GP：{n_active} / {adata.varm['nichecompass_gp_targets'].shape[-1]}")

    # 5) 建模
    model = call_with_supported(NicheCompass, adata, **MODEL_KWARGS)

    train_kwargs = dict(TRAIN_KWARGS)
    train_kwargs["edge_batch_size"] = int(p.get("edge_batch_size", 4096))
    train_kwargs["n_epochs"] = int(args.epochs)
    if args.method_kwargs:
        train_kwargs.update(json.loads(args.method_kwargs))

    t = time.time()
    call_with_supported(model.train, **train_kwargs)
    log(f"  [{name}] 训练完成，用时 {(time.time() - t) / 60:.1f} min")

    # 6) embedding 搬回原 adata（保住 gt / batch / spatial）
    emb = np.asarray(model.adata.obsm[LATENT_KEY], dtype=np.float32)
    if emb.shape[0] != adata.n_obs:
        raise RuntimeError(f"{name}: latent 行数 {emb.shape[0]} 与细胞数 {adata.n_obs} 不符")
    adata.obsm[LATENT_KEY] = emb
    log(f"  [{name}] embedding：{emb.shape}")
    return adata


if __name__ == "__main__":
    raise SystemExit(launch("NicheCompass", "leiden", PARAMS, run_method))
