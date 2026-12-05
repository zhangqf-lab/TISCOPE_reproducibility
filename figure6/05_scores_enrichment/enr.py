import scanpy as sc
import gseapy as gp
import pandas as pd
import os
from tqdm.auto import tqdm
import time

# os.environ["http_proxy"] = "http://172.16.1.2:1080"
# os.environ["https_proxy"] = "http://172.16.1.2:1080"

gene_sets = [
    "KEGG_2021_Human",
    "GO_Biological_Process_2025",
    # "Reactome_Pathways_2024",
    "MSigDB_Hallmark_2020",
]

tm_vc = {
    "TM_7": 7,
    "TM_51": 7,
    "TM_2": 7,
    "TM_30": 7,
    "TM_33": 6,
    "TM_36": 6,
    "TM_23": 6,
    "TM_66": 6,
    "TM_40": 6,
    "TM_18": 6,
    "TM_50": 6,
    "TM_5": 6,
    "TM_82": 5,
    "TM_25": 5,
    "TM_61": 5,
    "TM_83": 5,
    "TM_15": 5,
    "TM_22": 5,
    "TM_62": 5,
    "TM_19": 5,
    "TM_41": 5,
    "TM_85": 4,
    "TM_57": 4,
    "TM_54": 4,
    # "Unknown": 4,
    "TM_12": 4,
    "TM_20": 4,
    "TM_42": 4,
    "TM_26": 4,
    "TM_29": 4,
    "TM_37": 4,
    "TM_52": 4,
    "TM_67": 4,
    "TM_13": 3,
    "TM_24": 3,
    "TM_56": 3,
    "TM_58": 3,
    "TM_39": 3,
    "TM_10": 3,
    "TM_60": 3,
    "TM_43": 3,
    "TM_46": 3,
    "TM_9": 3,
    "TM_47": 3,
    "TM_17": 3,
    "TM_88": 3,
    "TM_63": 3,
    "TM_59": 3,
    "TM_68": 3,
    "TM_81": 3,
    "TM_93": 3,
    "TM_72": 2,
    "TM_80": 2,
    "TM_8": 2,
    "TM_74": 2,
    "TM_4": 2,
    "TM_31": 2,
    "TM_34": 2,
    "TM_21": 2,
    "TM_65": 2,
    "TM_28": 2,
    "TM_79": 2,
    "TM_87": 2,
    "TM_84": 2,
    "TM_90": 2,
    "TM_77": 2,
    "TM_76": 2,
    "TM_70": 2,
    "TM_73": 2,
    "TM_71": 2,
    "TM_16": 2,
    "TM_1": 2,
    "TM_86": 2,
}


def main():
    tms = [tm for tm, count in tm_vc.items() if count >= 3]
    for tm in tqdm(tms, desc="TMs"):
        gene_list = pd.read_csv(f"./degs/{tm}.rnk.txt", header=None, index_col=0, sep="\t").index.tolist()
        gene_list = gene_list[:500]
        for gene_set in gene_sets:
            enr = gp.enrichr(
                gene_list=gene_list,
                gene_sets=gene_set,
                organism="Human",
                outdir=None,
                cutoff=0.05,
            )
            if enr.res2d.empty:
                print(f"No significant enrichment found for gene set: {gene_set} in {tm}.")
                continue
            outdir_enr = os.path.join("./enrs", tm, gene_set)
            os.makedirs(outdir_enr, exist_ok=True)
            outfile_enr = os.path.join(
                outdir_enr,
                "enr.tsv",
            )
            df = enr.res2d
            df.to_csv(outfile_enr, sep="\t", index=False)
            time.sleep(10)


if __name__ == "__main__":
    main()
