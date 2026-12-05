import argparse
import os

import pandas as pd
import scanpy as sc
from tqdm.auto import tqdm
import numpy as np

DATA_ROOTDIR = "/data3/ningweixi/spatial/novae/data/human"
INPUT_FILES = [
    "/kidney/Xenium_V1_hKidney_cancer_section_outs.h5ad",
    "/kidney/Xenium_V1_hKidney_nondiseased_section_outs.h5ad",
    "/colon/Xenium_V1_Human_Colorectal_Cancer_Addon_FFPE_outs.h5ad",
    "/colon/HumanColonCancerPatient1_region_0.h5ad",
    "/colon/Xenium_V1_Human_Colon_Cancer_P1_CRC_Add_on_FFPE_outs.h5ad",
    "/colon/Xenium_V1_Human_Colon_Cancer_P5_CRC_Add_on_FFPE_outs.h5ad",
    "/colon/Xenium_V1_hColon_Cancer_Add_on_FFPE_outs.h5ad",
    "/colon/HumanColonCancerPatient2_region_0.h5ad",
    "/colon/Xenium_V1_Human_Colon_Cancer_P2_CRC_Add_on_FFPE_outs.h5ad",
    "/colon/Xenium_V1_hColon_Cancer_Base_FFPE_outs.h5ad",
    "/colon/Xenium_V1_hColon_Non_diseased_Add_on_FFPE_outs.h5ad",
    "/colon/Xenium_V1_hColon_Non_diseased_Base_FFPE_outs.h5ad",
    # '/lymph_node/Xenium_Prime_Human_Lymph_Node_Reactive_FFPE_outs.h5ad',
    "/lymph_node/Xenium_V1_hLymphNode_nondiseased_section_outs.h5ad",
    "/breast/HumanBreastCancerPatient1_region_0.h5ad",
    "/breast/Xenium_V1_FFPE_Human_Breast_ILC_With_Addon_outs.h5ad",
    "/breast/Xenium_V1_FFPE_Human_Breast_IDC_With_Addon_outs.h5ad",
    "/breast/Xenium_V1_FFPE_Human_Breast_IDC_Big_2_outs.h5ad",
    "/breast/Xenium_V1_FFPE_Human_Breast_IDC_Big_1_outs.h5ad",
    "/breast/Xenium_V1_FFPE_Human_Breast_IDC_outs.h5ad",
    "/breast/Xenium_V1_FFPE_Human_Breast_ILC_outs.h5ad",
    "/skin/Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE_outs.h5ad",
    "/skin/Xenium_V1_hSkin_Melanoma_Base_FFPE_outs.h5ad",
    "/skin/HumanMelanomaPatient2_region_0.h5ad",
    "/skin/HumanMelanomaPatient1_region_0.h5ad",
    "/skin/Xenium_Prime_Human_Skin_FFPE_outs.h5ad",
    "/skin/Xenium_V1_hSkin_nondiseased_section_1_FFPE_outs.h5ad",
    "/liver/cosmx_cancer_liver.h5ad",
    "/liver/Xenium_V1_hLiver_cancer_section_FFPE_outs.h5ad",
    "/liver/HumanLiverCancerPatient1_region_0.h5ad",
    "/liver/HumanLiverCancerPatient2_region_0.h5ad",
    "/liver/cosmx_normal_liver.h5ad",
    "/liver/Xenium_V1_hLiver_nondiseased_section_FFPE_outs.h5ad",
    "/pancreas/Xenium_V1_Human_Ductal_Adenocarcinoma_FFPE_outs.h5ad",
    "/pancreas/Xenium_V1_hPancreas_Cancer_Add_on_FFPE_outs.h5ad",
    "/pancreas/cosmx_pancreas.h5ad",
    "/pancreas/Xenium_V1_human_Pancreas_FFPE_outs.h5ad",
    "/pancreas/Xenium_V1_hPancreas_nondiseased_section_outs.h5ad",
    "/lung/Xenium_V1_humanLung_Cancer_FFPE_outs.h5ad",
    "/lung/Visium_HD_Human_Lung_Cancer_Fixed_Frozen.h5ad",
    "/lung/Xenium_V1_Human_Lung_Cancer_Addon_FFPE_outs.h5ad",
    "/lung/Xenium_V1_hLung_cancer_section_outs.h5ad",
    "/lung/Xenium_Preview_Human_Lung_Cancer_With_Add_on_2_FFPE_outs.h5ad",
    "/lung/HumanLungCancerPatient2_region_0.h5ad",
    "/lung/HumanLungCancerPatient1_region_0.h5ad",
    "/lung/Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE_outs.h5ad",
    # '/brain/Xenium_V1_FFPE_Human_Brain_Alzheimers_With_Addon_outs.h5ad',
    "/brain/Xenium_V1_FFPE_Human_Brain_Glioblastoma_With_Addon_outs.h5ad",
    "/brain/Xenium_V1_Human_Brain_GBM_FFPE_outs.h5ad",
    "/brain/Xenium_V1_FFPE_Human_Brain_Healthy_With_Addon_outs.h5ad",
    # '/tonsil/Xenium_V1_hTonsil_follicular_lymphoid_hyperplasia_section_FFPE_outs.h5ad',
    # '/tonsil/Xenium_V1_hTonsil_reactive_follicular_hyperplasia_section_FFPE_outs.h5ad',
    "/ovarian/HumanOvarianCancerPatient2Slice2_region_0.h5ad",
    "/ovarian/HumanOvarianCancerPatient1_region_0.h5ad",
    "/ovarian/HumanOvarianCancerPatient2Slice1_region_0.h5ad",
    "/ovarian/Xenium_V1_Human_Ovarian_Cancer_Addon_FFPE_outs.h5ad",
    "/ovarian/HumanOvarianCancerPatient2Slice3_region_0.h5ad",
    "/uterine/HumanUterineCancerPatient2-ROCostain_region_0.h5ad",
    "/uterine/HumanUterineCancerPatient1_region_0.h5ad",
    "/uterine/HumanUterineCancerPatient2-RACostain_region_0.h5ad",
    "/bone_marrow/Xenium_V1_hBoneMarrow_acute_lymphoid_leukemia_section_outs.h5ad",
    "/prostate/HumanProstateCancerPatient1_region_0.h5ad",
    "/prostate/HumanProstateCancerPatient2_region_0.h5ad",
    "/prostate/Xenium_Prime_Human_Prostate_FFPE_outs.h5ad",
]
dset2tech = {
    "HumanUterineCancerPatient2-RACostain_region_0": "merscope",
    "Xenium_V1_Human_Colon_Cancer_P1_CRC_Add_on_FFPE": "xenium",
    "Xenium_V1_FFPE_Human_Breast_IDC_With_Addon": "xenium",
    "Xenium_Preview_Human_Lung_Cancer_With_Add_on_2_FFPE": "xenium",
    "cosmx_normal_liver": "cosmx",
    "HumanBreastCancerPatient1_region_0": "merscope",
    "Xenium_V1_FFPE_Human_Breast_IDC_Big_1": "xenium",
    "HumanOvarianCancerPatient1_region_0": "merscope",
    "HumanProstateCancerPatient2_region_0": "merscope",
    "Xenium_Prime_Human_Lymph_Node_Reactive_FFPE": "xenium",
    "Xenium_V1_hColon_Cancer_Base_FFPE": "xenium",
    "Xenium_V1_FFPE_Human_Breast_IDC": "xenium",
    "Xenium_V1_hPancreas_nondiseased_section": "xenium",
    "HumanUterineCancerPatient2-ROCostain_region_0": "merscope",
    "COSMX_lung_cancer": "cosmx",
    "HumanLungCancerPatient2_region_0": "merscope",
    "HumanOvarianCancerPatient2Slice2_region_0": "merscope",
    "Xenium_V1_Human_Colon_Cancer_P2_CRC_Add_on_FFPE": "xenium",
    "Xenium_V1_Human_Brain_GBM_FFPE": "xenium",
    "Xenium_V1_hTonsil_follicular_lymphoid_hyperplasia_section_FFPE": "xenium",
    "HumanColonCancerPatient1_region_0": "merscope",
    "HumanUterineCancerPatient1_region_0": "merscope",
    "Xenium_V1_human_Pancreas_FFPE": "xenium",
    "Xenium_V1_hTonsil_reactive_follicular_hyperplasia_section_FFPE": "xenium",
    "HumanProstateCancerPatient1_region_0": "merscope",
    "Xenium_V1_FFPE_Human_Breast_ILC": "xenium",
    "Xenium_V1_hColon_Cancer_Add_on_FFPE": "xenium",
    "Xenium_V1_hColon_Non_diseased_Base_FFPE": "xenium",
    "Xenium_V1_FFPE_Human_Breast_IDC_Big_2": "xenium",
    "Xenium_V1_Human_Colorectal_Cancer_Addon_FFPE": "xenium",
    "Xenium_V1_FFPE_Human_Breast_ILC_With_Addon": "xenium",
    "Xenium_V1_Human_Ductal_Adenocarcinoma_FFPE": "xenium",
    "Xenium_V1_hSkin_nondiseased_section_1_FFPE": "xenium",
    "Visium_HD_Human_Lung_Cancer_Fixed_Frozen": "visium_hd",
    "HumanOvarianCancerPatient2Slice1_region_0": "merscope",
    "HumanOvarianCancerPatient2Slice3_region_0": "merscope",
    "HumanColonCancerPatient2_region_0": "merscope",
    "cosmx_cancer_liver": "cosmx",
    "Xenium_V1_hPancreas_Cancer_Add_on_FFPE": "xenium",
    "Xenium_V1_Human_Ovarian_Cancer_Addon_FFPE": "xenium",
    "HumanLungCancerPatient1_region_0": "merscope",
    "Xenium_V1_hSkin_Melanoma_Base_FFPE": "xenium",
    "Xenium_V1_Human_Colon_Cancer_P5_CRC_Add_on_FFPE": "xenium",
    "Xenium_V1_hLymphNode_nondiseased_section": "xenium",
    "HumanMelanomaPatient1_region_0": "merscope",
    "Xenium_V1_hLiver_nondiseased_section_FFPE": "xenium",
    "Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE": "xenium",
    "HumanMelanomaPatient2_region_0": "merscope",
    "Xenium_V1_humanLung_Cancer_FFPE": "xenium",
    "cosmx_pancreas": "cosmx",
    "HumanLiverCancerPatient1_region_0": "merscope",
    "Xenium_Prime_Human_Skin_FFPE": "xenium",
    "HumanLiverCancerPatient2_region_0": "merscope",
    "Xenium_V1_Human_Lung_Cancer_Addon_FFPE": "xenium",
    "Xenium_Prime_Human_Prostate_FFPE": "xenium",
    "Xenium_V1_hBoneMarrow_acute_lymphoid_leukemia_section": "xenium",
    "Xenium_V1_hColon_Non_diseased_Add_on_FFPE": "xenium",
    "Xenium_V1_hKidney_cancer_section": "xenium",
    "Xenium_V1_hLiver_cancer_section_FFPE": "xenium",
    "Xenium_V1_FFPE_Human_Brain_Healthy_With_Addon": "xenium",
    "Xenium_V1_hLung_cancer_section": "xenium",
    "Xenium_V1_hKidney_nondiseased_section": "xenium",
    "Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE": "xenium",
    "Xenium_V1_FFPE_Human_Brain_Glioblastoma_With_Addon": "xenium",
    "Xenium_V1_FFPE_Human_Brain_Alzheimers_With_Addon": "xenium",
}
dset2cond = {
    "HumanUterineCancerPatient2-RACostain_region_0": "tumor",
    "Xenium_V1_Human_Colon_Cancer_P1_CRC_Add_on_FFPE": "tumor",
    "Xenium_V1_FFPE_Human_Breast_IDC_With_Addon": "tumor",
    "Xenium_Preview_Human_Lung_Cancer_With_Add_on_2_FFPE": "tumor",
    "cosmx_normal_liver": "healthy",
    "HumanBreastCancerPatient1_region_0": "tumor",
    "Xenium_V1_FFPE_Human_Breast_IDC_Big_1": "tumor",
    "HumanOvarianCancerPatient1_region_0": "tumor",
    "HumanProstateCancerPatient2_region_0": "tumor",
    "Xenium_Prime_Human_Lymph_Node_Reactive_FFPE": "tumor",
    "Xenium_V1_hColon_Cancer_Base_FFPE": "tumor",
    "Xenium_V1_FFPE_Human_Breast_IDC": "tumor",
    "Xenium_V1_hPancreas_nondiseased_section": "healthy",
    "HumanUterineCancerPatient2-ROCostain_region_0": "tumor",
    "COSMX_lung_cancer": "tumor",
    "HumanLungCancerPatient2_region_0": "tumor",
    "HumanOvarianCancerPatient2Slice2_region_0": "tumor",
    "Xenium_V1_Human_Colon_Cancer_P2_CRC_Add_on_FFPE": "tumor",
    "Xenium_V1_Human_Brain_GBM_FFPE": "tumor",
    "Xenium_V1_hTonsil_follicular_lymphoid_hyperplasia_section_FFPE": "tumor",
    "HumanColonCancerPatient1_region_0": "tumor",
    "HumanUterineCancerPatient1_region_0": "tumor",
    "Xenium_V1_human_Pancreas_FFPE": "healthy",
    "Xenium_V1_hTonsil_reactive_follicular_hyperplasia_section_FFPE": "tumor",
    "HumanProstateCancerPatient1_region_0": "tumor",
    "Xenium_V1_FFPE_Human_Breast_ILC": "tumor",
    "Xenium_V1_hColon_Cancer_Add_on_FFPE": "tumor",
    "Xenium_V1_hColon_Non_diseased_Base_FFPE": "healthy",
    "Xenium_V1_FFPE_Human_Breast_IDC_Big_2": "tumor",
    "Xenium_V1_Human_Colorectal_Cancer_Addon_FFPE": "tumor",
    "Xenium_V1_FFPE_Human_Breast_ILC_With_Addon": "tumor",
    "Xenium_V1_Human_Ductal_Adenocarcinoma_FFPE": "tumor",
    "Xenium_V1_hSkin_nondiseased_section_1_FFPE": "healthy",
    "Visium_HD_Human_Lung_Cancer_Fixed_Frozen": "tumor",
    "HumanOvarianCancerPatient2Slice1_region_0": "tumor",
    "HumanOvarianCancerPatient2Slice3_region_0": "tumor",
    "HumanColonCancerPatient2_region_0": "tumor",
    "cosmx_cancer_liver": "tumor",
    "Xenium_V1_hPancreas_Cancer_Add_on_FFPE": "tumor",
    "Xenium_V1_Human_Ovarian_Cancer_Addon_FFPE": "tumor",
    "HumanLungCancerPatient1_region_0": "tumor",
    "Xenium_V1_hSkin_Melanoma_Base_FFPE": "tumor",
    "Xenium_V1_Human_Colon_Cancer_P5_CRC_Add_on_FFPE": "tumor",
    "Xenium_V1_hLymphNode_nondiseased_section": "healthy",
    "HumanMelanomaPatient1_region_0": "tumor",
    "Xenium_V1_hLiver_nondiseased_section_FFPE": "healthy",
    "Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE": "healthy",
    "HumanMelanomaPatient2_region_0": "tumor",
    "Xenium_V1_humanLung_Cancer_FFPE": "tumor",
    "cosmx_pancreas": "tumor",
    "HumanLiverCancerPatient1_region_0": "tumor",
    "Xenium_Prime_Human_Skin_FFPE": "healthy",
    "HumanLiverCancerPatient2_region_0": "tumor",
    "Xenium_V1_Human_Lung_Cancer_Addon_FFPE": "tumor",
    "Xenium_Prime_Human_Prostate_FFPE": "healthy",
    "Xenium_V1_hBoneMarrow_acute_lymphoid_leukemia_section": "tumor",
    "Xenium_V1_hColon_Non_diseased_Add_on_FFPE": "healthy",
    "Xenium_V1_hKidney_cancer_section": "tumor",
    "Xenium_V1_hLiver_cancer_section_FFPE": "tumor",
    "Xenium_V1_FFPE_Human_Brain_Healthy_With_Addon": "healthy",
    "Xenium_V1_hLung_cancer_section": "tumor",
    "Xenium_V1_hKidney_nondiseased_section": "healthy",
    "Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE": "tumor",
    "Xenium_V1_FFPE_Human_Brain_Glioblastoma_With_Addon": "tumor",
    "Xenium_V1_FFPE_Human_Brain_Alzheimers_With_Addon": "tumor",
}


def make_parser():
    parser = argparse.ArgumentParser(description="Merge multiple AnnData objects into one.")
    # parser.add_argument(
    #     "--input_files",
    #     nargs="+",
    #     required=True,
    #     help="List of input AnnData files to merge."
    # )
    parser.add_argument("--output_file", required=True, help="Output file path for the merged AnnData object.")
    # parser.add_argument("--count_cutoff", type=int, default=None)
    # parser.add_argument("--prob_cutoff", type=float, default=None)
    # parser.add_argument("--top_cutoff", type=int, default=None)
    return parser


def main():
    args = make_parser().parse_args()
    # gene_info = pd.read_csv("/data3/liyuzhe/data/TISCOPE_data/novae_human_genes.csv", index_col=0)
    input_files = [DATA_ROOTDIR + file for file in INPUT_FILES]
    output_file = args.output_file
    output_dir = os.path.dirname(output_file)
    os.makedirs(output_dir, exist_ok=True)

    # count_cutoff = args.count_cutoff
    # prob_cutoff = args.prob_cutoff
    # top_cutoff = args.top_cutoff
    # # assert that only one and at least one of the three cutoffs is provided
    # cutoff_args = [count_cutoff, prob_cutoff, top_cutoff]
    # assert sum([arg is not None for arg in cutoff_args]) == 1, "Please provide exactly one of --count_cutoff, --prob_cutoff, or --top_cutoff."

    # print("Selecting genes based on cutoff...")
    # if count_cutoff is not None:
    #     genes = gene_info.loc[gene_info["count"] >= count_cutoff, "gene"].tolist()
    # elif prob_cutoff is not None:
    #     genes = gene_info.loc[gene_info["probability"] >= prob_cutoff, "gene"].tolist()
    # elif top_cutoff is not None:
    #     genes = gene_info.nlargest(top_cutoff, "count")["gene"].tolist()
    # else:
    #     raise ValueError("Please provide at least one of --count_cutoff, --prob_cutoff, or --top_cutoff.")
    # print(f"Number of genes selected: {len(genes)}")
    # print(f"Smallest count: {gene_info.loc[gene_info['gene'].isin(genes), 'count'].min()}")
    # print(f"Smallest probability: {gene_info.loc[gene_info['gene'].isin(genes), 'probability'].min()}")

    print("Reading and merging AnnData objects...")
    adatas = []
    adata_stats = []
    for file in tqdm(input_files):
        adata = sc.read_h5ad(file)
        adata.obs_names_make_unique()
        adata.var_names_make_unique()
        assert "slide_id" in adata.obs.columns, f"'slide_id' not found in obs columns of {file}."
        adata.obs["tissue"] = file.replace(DATA_ROOTDIR, "").lstrip("/").split("/")[0]
        adata.obs["dataset"] = file.replace(DATA_ROOTDIR, "").lstrip("/").split("/")[1].replace("_outs.h5ad", "").replace(".h5ad", "")
        adata_stats.append((file, adata.shape[0], adata.shape[1], adata.obs["tissue"].values[0], adata.obs["dataset"].values[0]))
        # genes_exist = [gene for gene in genes if gene in adata.var_names]
        # adata = adata[:, genes_exist]
        adatas.append(adata)
    adata_merged = sc.concat(adatas, join="outer", axis=0, label=None)
    adata_merged.obs_names_make_unique()
    adata_stats_df = pd.DataFrame(adata_stats, columns=["file", "n_cells", "n_genes", "tissue", "dataset"])
    print(f"Merged AnnData shape: {adata_merged.shape}")

    # save meta separately
    meta = adata_merged.obs
    meta_file = output_file.replace("adata.h5ad", "meta.csv")
    print(f"Writing meta to {meta_file}...")
    meta.to_csv(meta_file)

    meta_slim = adata_merged.obs[["tissue", "dataset", "slide_id"]]
    meta_slim_file = output_file.replace("adata.h5ad", "meta_slim.csv")
    print(f"Writing slim meta to {meta_slim_file}...")
    meta_slim.to_csv(meta_slim_file)

    # remove meta from adata to avoid error
    adata_merged.obs = adata_merged.obs[["tissue", "dataset", "slide_id"]]
    adata_merged.obs["technology"] = adata_merged.obs["dataset"].map(dset2tech).astype("category")
    adata_merged.obs["condition"] = adata_merged.obs["dataset"].map(dset2cond).astype("category")
    # assert no nan in any of the columns
    for col in adata_merged.obs.columns:
        assert not adata_merged.obs[col].isna().any(), f"NaN found in obs column {col}."

    print(f"Writing merged AnnData to {output_file}...")
    adata_merged.write_h5ad(output_file)
    adata_stats_df.to_csv(os.path.join(output_dir, "adata_stats.csv"), index=False)
    print("Done.")

    # print("Splitting adata into train and infer...")
    # # select half from each tissue (if odd, put the extra one in infer)
    # train_dsets = []
    # infer_dsets = []
    # for tissue in adata_stats_df["tissue"].unique():
    #     dsets = adata_stats_df.loc[adata_stats_df["tissue"] == tissue, "dataset"].tolist()
    #     mid = len(dsets) // 2
    #     train_dsets.extend(dsets[:mid])
    #     infer_dsets.extend(dsets[mid:])
    #     print(f"Tissue: {tissue}, Train datasets: {dsets[:mid]}, Infer datasets: {dsets[mid:]}")
    # adata_train = adata_merged[adata_merged.obs["dataset"].isin(train_dsets), :]
    # adata_infer = adata_merged[adata_merged.obs["dataset"].isin(infer_dsets), :]
    # print(f"Train AnnData shape: {adata_train.shape}")
    # print(f"Infer AnnData shape: {adata_infer.shape}")
    # train_file = output_file.replace("adata.h5ad", "adata_train.h5ad")
    # infer_file = output_file.replace("adata.h5ad", "adata_infer.h5ad")
    # print(f"Writing train AnnData to {train_file}...")
    # adata_train.write_h5ad(train_file)
    # print(f"Writing infer AnnData to {infer_file}...")
    # adata_infer.write_h5ad(infer_file)
    # print("Done.")


if __name__ == "__main__":
    main()
