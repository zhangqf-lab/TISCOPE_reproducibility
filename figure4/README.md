# Figure 4 · Mouse colitis

Panel 4a is the experimental design schematic. The study has two expression files spanning days 0–21 and day 35. The compact annotation view contains the final cell identifiers, module assignments, original annotations, spatial coordinates and UMAP.

## Use study annotations

1. From `analysis` run `python 00_sections.py` for 4b, 4e–f and the UMAP panels in S20. The script lists the five study sections explicitly. It draws each condition against the other cells.
2. Run `python prepare_published.py` once to stage the metadata, tables and 17 CellChat objects in `../results`. Use `--expression` on that first invocation only if the expression matrix is needed. Expression is joined by original cell ID, because the archive and the input cohorts have different row orders.
3. Run `01_modules.ipynb` with the Python kernel for 4d, 4g and 4h. The default reads the archived annotation view and GO tables. Run `02_cell_class_enrichment.ipynb` with the R kernel for 4c and S20c.
4. From `cellchat`, run `04_merge.ipynb` in R, `python 05_flow.py`, then `06_heatmap.ipynb` and `07_chords.ipynb` in R for 4i–k and the S20 communication panels. Alternatively use the staged flow tables for the downstream plots.

## Refit and annotate

Use a separate working copy for a new fit. From `integration` run `python 01_integrate.py`, then the Python notebooks `02_cluster.ipynb` and `03_annotate.ipynb`. Inspect the historical cluster splits and module-to-name mapping before carrying them over to another fit. The numbered clusters and the manually curated interpretation can change across runs. The downstream object is `figure4/results/adata_TM_anno.h5ad`.

From `analysis` run `python 00_sections.py --atlas ../results/adata_TM_anno.h5ad`. In `01_modules.ipynb` set `USE_FIT = True` to use that object. For fresh GO analysis set `RECOMPUTE_GO = True` as well. This requires expression and sends gene lists to Enrichr. GO annotations may change over time. Keep the GO results associated with the selected annotation set. Run the R enrichment notebook on the matching exported metadata.

For new communication inference, run `python 01_export.py` then `Rscript 02_cellchat.R` from `cellchat`. These operations can be memory-intensive. They create per-module inputs and CellChat objects for the merge and plotting steps. `Diff_CCI.py` supports the Python spatial analysis. The modified CellChat probability calculation uses the module-specific spatial weights. Use a compatible CellChat version.
