import logging
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from anutils import add_mpl_fontdir

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
# set logger fmt
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
ch = logging.StreamHandler()
ch.setFormatter(formatter)
logger.addHandler(ch)

add_mpl_fontdir("/data1/ningweixi/fonts/helvetica-255")
plt.rcParams["font.family"] = "Helvetica"
plt.rcParams["pdf.fonttype"] = 42
sc.set_figure_params(dpi=80, dpi_save=144, figsize=(4, 4), vector_friendly=True)
figdir = "./figures/spatial_check_20251222/"
os.makedirs(figdir, exist_ok=True)
sc.settings.figdir = figdir

logger.info("Loading adata...")
adata = sc.read_h5ad("/data3/ningweixi/spatial/novae_merged_20251218/adata_w_meta_full.h5ad")

res = "1.5"
logger.info(f"Loading leiden clustering at resolution {res}...")
leiden = pd.read_table(f"/data3/ningweixi/spatial/novae_merged_20251218/leiden_{res}.txt", index_col=0, header=None)
adata.obs[f"leiden_{res}"] = leiden.loc[adata.obs_names, 1].values
min_cells = 500

vc = adata.obs[f"leiden_{res}"].value_counts()
leidens_keep = vc[vc >= min_cells].index
adata.obs["TM"] = np.nan
for i, x in enumerate(leidens_keep):
    adata.obs.loc[adata.obs[f"leiden_{res}"] == x, "TM"] = "TM_" + str(i + 1)
adata.obs["TM"] = pd.Categorical(adata.obs["TM"], categories=[f"TM_{i}" for i in range(1, len(leidens_keep) + 1)])
adata.obs["TM"].value_counts()

TM_colors = {
    "TM_1": "#ffff00",
    "TM_2": "#1ce6ff",
    "TM_3": "#ff34ff",
    "TM_4": "#ff4a46",
    "TM_5": "#008941",
    "TM_6": "#006fa6",
    "TM_7": "#a30059",
    "TM_8": "#ffdbe5",
    "TM_9": "#7a4900",
    "TM_10": "#0000a6",
    "TM_11": "#63ffac",
    "TM_12": "#b79762",
    "TM_13": "#004d43",
    "TM_14": "#8fb0ff",
    "TM_15": "#997d87",
    "TM_16": "#5a0007",
    "TM_17": "#809693",
    "TM_18": "#6a3a4c",
    "TM_19": "#1b4400",
    "TM_20": "#4fc601",
    "TM_21": "#3b5dff",
    "TM_22": "#4a3b53",
    "TM_23": "#ff2f80",
    "TM_24": "#61615a",
    "TM_25": "#ba0900",
    "TM_26": "#6b7900",
    "TM_27": "#00c2a0",
    "TM_28": "#ffaa92",
    "TM_29": "#ff90c9",
    "TM_30": "#b903aa",
    "TM_31": "#d16100",
    "TM_32": "#ddefff",
    "TM_33": "#000035",
    "TM_34": "#7b4f4b",
    "TM_35": "#a1c299",
    "TM_36": "#300018",
    "TM_37": "#0aa6d8",
    "TM_38": "#013349",
    "TM_39": "#00846f",
    "TM_40": "#372101",
    "TM_41": "#ffb500",
    "TM_42": "#c2ffed",
    "TM_43": "#a079bf",
    "TM_44": "#cc0744",
    "TM_45": "#c0b9b2",
    "TM_46": "#c2ff99",
    "TM_47": "#001e09",
    "TM_48": "#00489c",
    "TM_49": "#6f0062",
    "TM_50": "#0cbd66",
    "TM_51": "#eec3ff",
    "TM_52": "#456d75",
    "TM_53": "#b77b68",
    "TM_54": "#7a87a1",
    "TM_55": "#788d66",
    "TM_56": "#885578",
    "TM_57": "#fad09f",
    "TM_58": "#ff8a9a",
    "TM_59": "#d157a0",
    "TM_60": "#bec459",
    "TM_61": "#456648",
    "TM_62": "#0086ed",
    "TM_63": "#886f4c",
    "TM_64": "#34362d",
    "TM_65": "#b4a8bd",
    "TM_66": "#00a6aa",
    "TM_67": "#452c2c",
    "TM_68": "#636375",
    "TM_69": "#a3c8c9",
    "TM_70": "#ff913f",
    "TM_71": "#938a81",
    "TM_72": "#575329",
    "TM_73": "#00fecf",
    "TM_74": "#b05b6f",
    "TM_75": "#8cd0ff",
    "TM_76": "#3b9700",
    "TM_77": "#04f757",
    "TM_78": "#c8a1a1",
    "TM_79": "#1e6e00",
    "TM_80": "#7900d7",
    "TM_81": "#a77500",
    "TM_82": "#6367a9",
    "TM_83": "#a05837",
    "TM_84": "#6b002c",
    "TM_85": "#772600",
    "TM_86": "#d790ff",
    "TM_87": "#9b9700",
    "TM_88": "#549e79",
    "TM_89": "#fff69f",
    "TM_90": "#201625",
    "TM_91": "#72418f",
    "TM_92": "#bc23ff",
    "TM_93": "#99adc0",
    "TM_94": "#3a2465",
    "TM_95": "#922329",
    "TM_96": "#5b4534",
    "TM_97": "#fde8dc",
    "TM_98": "#404e55",
    "TM_99": "#0089a3",
    "TM_100": "#cb7e98",
}
adata.uns["TM_colors"] = TM_colors

interested_tms = ["TM_48", "TM_28", "TM_17", "TM_22"]
logger.info(f"Plotting {interested_tms}...")

enr_df = pd.read_csv(os.path.join("./figures/20251218", "TM_tissue_enrichment_matrix.tsv"), sep="\t", index_col=0).T
enr_thresh = 1.0

slide_tm_ratio_thresh = 0.01
slide_tm_count_thresh = 500
for tm in interested_tms:
    logger.info(f"Processing {tm}...")
    tm_enriched_tissues = enr_df.index[enr_df[tm] >= enr_thresh].tolist()
    logger.info(f"TM {tm} enriched tissues: {tm_enriched_tissues}")
    tissue_slide_dict = {}
    for tissue in tm_enriched_tissues:
        tissue_slide_dict[tissue] = []
        slides = adata[(adata.obs["tissue"] == tissue) & (adata.obs["condition"] == "tumor")].obs["slide_id"].unique().tolist()
        for slide in slides:
            adata_sub = adata[(adata.obs["tissue"] == tissue) & (adata.obs["condition"] == "tumor") & (adata.obs["slide_id"] == slide)]
            total_cells = adata_sub.n_obs
            tm_cells = (adata_sub.obs["TM"] == tm).sum()
            tm_ratio = tm_cells / total_cells
            if (tm_cells >= slide_tm_count_thresh) and (tm_ratio >= slide_tm_ratio_thresh):
                tissue_slide_dict[tissue].append(slide)
        slides = tissue_slide_dict[tissue]
        logger.info(f"Slides to plot for {tm} in {tissue}: {slides}")
    # make a figure: each row is a tissue. each column is a slide.
    n_rows = len(tissue_slide_dict)
    n_cols = max([len(slides) for slides in tissue_slide_dict.values()])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows), squeeze=False)
    fig.subplots_adjust(wspace=0.5, hspace=0.5)
    for i, (tissue, slides) in enumerate(tissue_slide_dict.items()):
        for j, slide in enumerate(slides):
            logger.info(f"Plotting {tm} in {tissue}, slide {slide}...")
            ax = axes[i, j]
            sc.pl.embedding(
                adata[adata.obs["slide_id"] == slide],
                basis="spatial",
                color="TM",
                groups=[tm],
                title=f"{tissue}\n{slide}",
                ax=ax,
                show=False,
                legend_loc=None,
            )
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("")
            ax.set_ylabel("")
            if j == 0:
                ax.set_ylabel(tissue, fontsize="x-large")
        # hide unused axes
        for j in range(len(slides), n_cols):
            axes[i, j].axis("off")
    fig.savefig(os.path.join(figdir, f"{tm}_enriched_slides.pdf"), dpi=144, bbox_inches="tight")
    plt.close(fig)
