# Figure 6 · Human pan-cancer spatial atlas

## Analysis with the archived atlas

Use the analysis environment from `analysis`. Only the first two entries need the complete embedding. Individual panels may still be memory-intensive because the atlas contains 24,015,069 cells.

| Entry | Panels and inputs |
| --- | --- |
| `python 00_counts.py` | Source counts for 6a and the tissue bar chart for 6b. The source illustration is a schematic. |
| `01_pan_cancer.ipynb` | 6c–f, enrichment calculations for 6g and S24 atlas views. Uses cell annotations, spatial coordinates and UMAP in `artifacts/figure6/embedding.h5ad`. |
| `02_summary.ipynb` | 6g. Uses the enrichment and per-module signature tables under `data/figure6`. |
| `03_slides.ipynb` | 6h–i and S24 representative slide panels. Uses four small score views and matching annotations under `data/figure6`. Cell types are joined by observed cell ID. |

The reference includes 12,922,353 training cells. The first projection expands the atlas to 23,243,833 cells. The final projection adds 771,236 NSCLC cells with corrected slide identifiers. Use `obs.atlas_stage` and the boundaries in `pairing.json` for these stages. The original `projection` annotation reflects the final projection. The 100-gene ordered panel and feature masks are in `data/figure6`.

## Rebuild with the masked implementation

The full human expression cohorts and the NSCLC expression matrix are external. Supply the preprocessed files named in [cohorts.txt](training/cohorts.txt) under `data/external/figure6`, preserving feature symbols, cell IDs, `obs.slide_id` and `obsm.spatial`. Add `NSCLC.h5ad` with corrected slide IDs and `obs.dataset` set to `COSMX_lung_cancer`, plus `meta.tsv` containing niche and cell_type columns indexed by original NSCLC cell ID. These are external annotations for comparison.

From `training`, use a new interpreter for this figure. Its local `tiscope` source provides the study-specific feature masks and cached graph. Keep the full-feature and panel matrices in the same cell order. Rebuild the graph if cells or preprocessing change.

```bash
bash run.sh prepare
bash run.sh graph
bash run.sh train
bash run.sh project
bash run.sh cluster
```

Run `annotate.ipynb` with the same study inputs to produce `../results/adata_w_meta.h5ad`. The Leiden resolution is 1.5. Clusters with at least 500 cells are assigned numbered modules in order of size. The original module numbers are specific to that clustering.

## Recompute signature summaries

From `signatures`, run the following steps only with the full external expression data.

```bash
python restore_expression.py
python calculate_ct_signature_scores.py
python calculate_hallmark_signature_scores.py
```

Then run `aggregate.ipynb` to create the per-module tables. In `analysis`, set `ATLAS` to `../results/adata_w_meta.h5ad` for the atlas notebook and use `--atlas` for the count script. For a fresh 6g panel, set `ENR` to `figures/20251218` and `SCORES` to `../results` in the summary notebook. The combined panel displays modules enriched in at least two tissue types. The archived slide views remain separate from new fits. S25 survival curves are outside this package.
