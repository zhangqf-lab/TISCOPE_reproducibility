import argparse
import os

import scanpy as sc

# infer_datasets = [
#     "HumanColonCancerPatient2_region_0",
#     "HumanLiverCancerPatient2_region_0",
#     "HumanLungCancerPatient1_region_0",
#     "HumanLungCancerPatient2_region_0",
#     "HumanMelanomaPatient1_region_0",
#     "HumanOvarianCancerPatient2Slice1_region_0",
#     "HumanOvarianCancerPatient2Slice3_region_0",
#     "HumanProstateCancerPatient2_region_0",
#     "HumanUterineCancerPatient1_region_0",
#     "HumanUterineCancerPatient2-RACostain_region_0",
#     "Xenium_Preview_Human_Lung_Cancer_With_Add_on_2_FFPE",
#     "Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE",
#     "Xenium_V1_FFPE_Human_Brain_Healthy_With_Addon",
#     "Xenium_V1_FFPE_Human_Breast_IDC",
#     "Xenium_V1_FFPE_Human_Breast_IDC_Big_1",
#     "Xenium_V1_FFPE_Human_Breast_IDC_Big_2",
#     "Xenium_V1_FFPE_Human_Breast_ILC",
#     "Xenium_V1_Human_Brain_GBM_FFPE",
#     "Xenium_V1_Human_Colon_Cancer_P2_CRC_Add_on_FFPE",
#     "Xenium_V1_Human_Ovarian_Cancer_Addon_FFPE",
#     "Xenium_V1_hBoneMarrow_acute_lymphoid_leukemia_section",
#     "Xenium_V1_hColon_Cancer_Base_FFPE",
#     "Xenium_V1_hColon_Non_diseased_Add_on_FFPE",
#     "Xenium_V1_hColon_Non_diseased_Base_FFPE",
#     "Xenium_V1_hKidney_nondiseased_section",
#     "Xenium_V1_hLiver_nondiseased_section_FFPE",
#     "Xenium_V1_hLymphNode_nondiseased_section",
#     "Xenium_V1_hPancreas_nondiseased_section",
#     "Xenium_V1_hSkin_nondiseased_section_1_FFPE",
#     # "Xenium_V1_hTonsil_reactive_follicular_hyperplasia_section_FFPE",
#     "Xenium_V1_human_Pancreas_FFPE",
#     "cosmx_normal_liver",
# ]
# train_datasets = [
#     "HumanBreastCancerPatient1_region_0",
#     "HumanColonCancerPatient1_region_0",
#     "HumanLiverCancerPatient1_region_0",
#     "HumanMelanomaPatient2_region_0",
#     "HumanOvarianCancerPatient1_region_0",
#     "HumanOvarianCancerPatient2Slice2_region_0",
#     "HumanProstateCancerPatient1_region_0",
#     "HumanUterineCancerPatient2-ROCostain_region_0",
#     "Visium_HD_Human_Lung_Cancer_Fixed_Frozen",
#     # "Xenium_Prime_Human_Lymph_Node_Reactive_FFPE",
#     # "Xenium_V1_FFPE_Human_Brain_Alzheimers_With_Addon",
#     "Xenium_Prime_Human_Prostate_FFPE",
#     "Xenium_Prime_Human_Skin_FFPE",
#     "Xenium_V1_FFPE_Human_Brain_Glioblastoma_With_Addon",
#     "Xenium_V1_FFPE_Human_Breast_IDC_With_Addon",
#     "Xenium_V1_FFPE_Human_Breast_ILC_With_Addon",
#     "Xenium_V1_Human_Colon_Cancer_P1_CRC_Add_on_FFPE",
#     "Xenium_V1_Human_Colon_Cancer_P5_CRC_Add_on_FFPE",
#     "Xenium_V1_Human_Colorectal_Cancer_Addon_FFPE",
#     "Xenium_V1_Human_Ductal_Adenocarcinoma_FFPE",
#     "Xenium_V1_Human_Lung_Cancer_Addon_FFPE",
#     "Xenium_V1_hColon_Cancer_Add_on_FFPE",
#     "Xenium_V1_hKidney_cancer_section",
#     "Xenium_V1_hLiver_cancer_section_FFPE",
#     "Xenium_V1_hLung_cancer_section",
#     "Xenium_V1_hPancreas_Cancer_Add_on_FFPE",
#     "Xenium_V1_hSkin_Melanoma_Base_FFPE",
#     # "Xenium_V1_hTonsil_follicular_lymphoid_hyperplasia_section_FFPE",
#     "Xenium_V1_humanLung_Cancer_FFPE",
#     "Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE",
#     "cosmx_cancer_liver",
#     "cosmx_pancreas",
# ]
train_datasets = [
    "HumanBreastCancerPatient1_region_0",
    "HumanColonCancerPatient2_region_0",
    "HumanLiverCancerPatient2_region_0",
    "HumanLungCancerPatient1_region_0",
    "HumanMelanomaPatient1_region_0",
    "HumanOvarianCancerPatient1_region_0",
    "HumanOvarianCancerPatient2Slice1_region_0",
    "HumanOvarianCancerPatient2Slice3_region_0",
    "HumanProstateCancerPatient1_region_0",
    "HumanUterineCancerPatient2-RACostain_region_0",
    "HumanUterineCancerPatient2-ROCostain_region_0",
    "Visium_HD_Human_Lung_Cancer_Fixed_Frozen",
    "Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE",
    "Xenium_V1_FFPE_Human_Brain_Glioblastoma_With_Addon",
    "Xenium_V1_FFPE_Human_Breast_IDC_With_Addon",
    "Xenium_V1_FFPE_Human_Breast_ILC",
    "Xenium_V1_FFPE_Human_Breast_ILC_With_Addon",
    "Xenium_V1_Human_Brain_GBM_FFPE",
    "Xenium_V1_Human_Colon_Cancer_P1_CRC_Add_on_FFPE",
    "Xenium_V1_Human_Colorectal_Cancer_Addon_FFPE",
    "Xenium_V1_Human_Ductal_Adenocarcinoma_FFPE",
    "Xenium_V1_Human_Lung_Cancer_Addon_FFPE",
    "Xenium_V1_hBoneMarrow_acute_lymphoid_leukemia_section",
    "Xenium_V1_hColon_Cancer_Base_FFPE",
    "Xenium_V1_hColon_Non_diseased_Add_on_FFPE",
    "Xenium_V1_hKidney_nondiseased_section",
    "Xenium_V1_hLiver_nondiseased_section_FFPE",
    "Xenium_V1_hLymphNode_nondiseased_section",
    "Xenium_V1_hPancreas_Cancer_Add_on_FFPE",
    "Xenium_V1_hSkin_Melanoma_Base_FFPE",
    "Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE",
    "cosmx_cancer_liver",
    "cosmx_pancreas",
]
infer_datasets = [
    "HumanColonCancerPatient1_region_0",
    "HumanLiverCancerPatient1_region_0",
    "HumanLungCancerPatient2_region_0",
    "HumanMelanomaPatient2_region_0",
    "HumanOvarianCancerPatient2Slice2_region_0",
    "HumanProstateCancerPatient2_region_0",
    "HumanUterineCancerPatient1_region_0",
    "Xenium_Preview_Human_Lung_Cancer_With_Add_on_2_FFPE",
    "Xenium_Prime_Human_Prostate_FFPE",
    "Xenium_Prime_Human_Skin_FFPE",
    "Xenium_V1_FFPE_Human_Brain_Healthy_With_Addon",
    "Xenium_V1_FFPE_Human_Breast_IDC",
    "Xenium_V1_FFPE_Human_Breast_IDC_Big_1",
    "Xenium_V1_FFPE_Human_Breast_IDC_Big_2",
    "Xenium_V1_Human_Colon_Cancer_P2_CRC_Add_on_FFPE",
    "Xenium_V1_Human_Colon_Cancer_P5_CRC_Add_on_FFPE",
    "Xenium_V1_Human_Ovarian_Cancer_Addon_FFPE",
    "Xenium_V1_hColon_Cancer_Add_on_FFPE",
    "Xenium_V1_hColon_Non_diseased_Base_FFPE",
    "Xenium_V1_hKidney_cancer_section",
    "Xenium_V1_hLiver_cancer_section_FFPE",
    "Xenium_V1_hLung_cancer_section",
    "Xenium_V1_hPancreas_nondiseased_section",
    "Xenium_V1_hSkin_nondiseased_section_1_FFPE",
    "Xenium_V1_humanLung_Cancer_FFPE",
    "Xenium_V1_human_Pancreas_FFPE",
    "cosmx_normal_liver",
]


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_anndata",
        type=str,
        required=True,
        help="Path to input AnnData file.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save output files.",
    )
    return parser


def main():
    args = build_parser().parse_args()
    input_anndata = args.input_anndata
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    print("Reading AnnData...")
    adata = sc.read_h5ad(input_anndata)

    split_by = "dataset"
    train_adata = adata[adata.obs[split_by].isin(train_datasets)]
    infer_adata = adata[adata.obs[split_by].isin(infer_datasets)]

    train_output_path = os.path.join(output_dir, "adata_train.h5ad")
    infer_output_path = os.path.join(output_dir, "adata_infer.h5ad")

    train_adata.write_h5ad(train_output_path)
    print(f"Training data saved to {train_output_path} with {train_adata.shape[0]} cells.")
    infer_adata.write_h5ad(infer_output_path)
    print(f"Inference data saved to {infer_output_path} with {infer_adata.shape[0]} cells.")


if __name__ == "__main__":
    main()
