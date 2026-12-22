# Figure 5 · Mouse brain spatial atlas

## Study atlas

From `analysis` use `python 00_projection.py` for the tissue, query and dataset panels in 5a–d. Run the following Python notebooks from that directory.

| Entry | Output |
| --- | --- |
| `01_atlas_panels.ipynb` | 5e, per-dataset UMAPs, composition and the circular plot |
| `02_transfer.ipynb` | S21a, label transfer to the two additional healthy cohorts |
| `03_gbm.ipynb` | Tissue and module correspondence, GBM enrichment and example slices for S22–23 |
| `04_kegg.ipynb` | S23 pathway analysis. Uses the included GBM expression data and requires network access to Enrichr. |

The first three notebooks use `artifacts/figure5/embedding.h5ad`. For a new fit pass `--atlas ../results/atlas.h5ad` to the script and change `ATLAS` in the notebooks. Marker-expression panels requiring GBM measurements cannot be recovered from latent coordinates alone. The exact S23 marker display is not included.

The archive contains 5,417,441 reference cells and 2,173,884 projected cells, for 7,591,325 rows in total. The projection group includes the two additional healthy ABCA cohorts and the GBM cohort. The ordered [90-gene panel](training/features.txt) matches the checkpoint. It was originally obtained from the intersection of genes measured across the ABCA, CNS, Xenium and GBM inputs, including the projection cohorts. Only reference cells were used to fit the reference model. The panel and study preprocessing use information about the participating assays.

## Optional reconstruction from expression

The data directory includes the following inputs under `data/external/figure5/`. Keep the paths intact when running the training and annotation steps.

```text
adata_Zhuang-ABCA.h5ad
Zhuang-ABCA-1-raw.h5ad
Zhuang-ABCA-2-raw.h5ad
Zhuang-ABCA-3-raw.h5ad
Zhuang-ABCA-4-raw.h5ad
mouse_cns/adata.h5ad
adata_multisection_nuclei_r1_with_annotations.h5ad
GSE266969/adata.h5ad
GSE266969/adata_cc_anno.h5ad
GSE266969/adata_celltype.h5ad
```

From `training`, use the standard TISCOPE environment.

1. Run `python 01_atlas.py --gpu 0`. This uses the fixed ordered panel and the study normalization before separating the reference from the queries. ABCA 1 and 3, CNS and the healthy Xenium cohort form the training reference. ABCA 2 and 4 and GBM are projected. `--project-only` expects an existing matched reference object and weights under `../results`.
2. Run `python 02_metadata.py` to read only the annotation columns needed downstream. Run `03_harmonize.ipynb` to join by cell ID and apply the original tissue dictionaries. The projected object retains its own latent coordinates and observations.
3. Run `python 04_louvain.py 0.75` and `05_modules.ipynb`. The study rule retained Louvain IDs 0–29 and grouped additional IDs under Unknown. Numerical IDs can change between fits. Review the annotation mapping before associating a new cluster with a reported TM number.
4. Use `../results/atlas.h5ad` for analyses of this fit. The historical checkpoint comes from the original atlas training run. Exact compatibility with a newly fitted reference has not been established.

## Cross-tissue controls for S21b–e

From `controls`, `01_preprocess.py` reads `MOSTA/Mouse_brain_cell_bin.h5ad` and `LISTA/All_stage_expression_stereo-seq.h5ad` under the same external root. The included `Heart.h5ad` contains 157,432 heart cells from the original joint preprocessing run, with spatial coordinates, batch labels and normalized, log-transformed expression in the 90-gene panel order. The original workflow filled the missing heart feature `NEUROD6` with zeros. Use this file directly for the optional heart query. A reconstructed reference and model from the training directory are required.

```bash
python 01_preprocess.py
python 02_project.py --heart ../../../data/external/figure5/Heart.h5ad
python 03_label_transfer.py --query-datasets MOSTA,LISTA,Heart
python 04_plot.py --query-datasets MOSTA,LISTA,Heart --figures lista_spatial,mosta_spatial,umap,violin
```

Omit the heart input and use the default two-query options for a reduced control analysis. Weighted label transfer follows the HLCA approach.
