# Interpreting the reproduction workflows

## Analysis inputs

The study displays, model fitting and metric calculations have separate entry points. Machine-specific paths and intermediate transfers between collaborators have been replaced by figure-local inputs and outputs. Compact H5AD views omit expression when the analysis requires only coordinates or labels. Figures 5 and 6 use a separate archive of paired model weights, features, cell IDs and latent coordinates.

Use a single run for each benchmark row. The main Figure 2 workflow takes the clustering shown in that run's plots for ARI and NMI. The other eight metrics use the corresponding latent and annotations. TISCOPE and SPACE use Louvain, CAST uses KMeans and the other spatial runners use Leiden by default. The study configurations include dataset-specific clustering parameters. Some workflows use the number of annotated tissue classes to choose K or search for a clustering resolution. This is relevant when interpreting cluster agreement.

For each dataset, scale each raw metric separately across the compared methods using Min–Max scaling. Keep the same method set for comparable aggregate scores.

| Group | Components | Weight |
| --- | --- | --- |
| Biological conservation | Isolated labels, NMI, ARI, silhouette label, tLISI | 0.6 |
| Batch correction | Silhouette batch, iLISI, KBET, graph connectivity | 0.3 |
| Over-correction prevention | OPS, computed as one minus the TISCOPE overcorrection score | 0.1 |

Each group score is the arithmetic mean of its scaled components. Average the weighted dataset totals equally across the five benchmark datasets. A value of 1 in a scaled column can denote the best observed method even when its raw score is below 1. See `figure2/metrics/score_runs.py` for the calculation.

The historical summary table is available with `--archived` for comparison with the manuscript. Some study display and metric files come from distinct model runs, including STAligner on AB and developing heart. Treat those assets as historical outputs. Fresh runs use the matching labels and embeddings from the same source. The heart-injury analysis remains a separate comparison.

## Atlas annotations

* Figure 4 retains the study-specific Louvain subdivisions, manual module names, condition labels and selected slices. The archive and raw input files differ in cell order. The reconstruction uses cell IDs.
* Figure 5 retains the study gene panel, reference/query assignment and harmonization dictionaries. Panel membership was defined using assay coverage across cohorts. Model fitting uses the reference cells. The historical archive represents the mouse atlas projection with annotations.
* Figure 6 uses a separate masked implementation for training. The final NSCLC projection uses corrected slide identifiers. The signature analyses need the measured genes for each contributing dataset. The projected 100-gene panel alone is insufficient for these calculations.

## Publication boundaries

This repository contains scripts and cleared notebooks. Per-figure READMEs specify where only archived results can be replotted. No response-only experiments are part of the workflow. The study-specific plotting and annotation choices, including selected slices, can be inspected directly in the source. A fresh stochastic fit may require relabeling clusters before comparing a specific module to the study.
