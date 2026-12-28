# Figure 2 · Integration

This directory covers model fitting, label transfer, numerical evaluation and table export. It contains no figure rendering scripts. Run each command from the directory named in its section. Place `data/` alongside the repository and use the [environment guide](../docs/environments.md) for each method.

| Analysis | Where to start | Results |
| --- | --- | --- |
| Five-dataset benchmark and heart injury · Fig. 2, S1–7 and S9 | [benchmark](benchmark/) | Embeddings, cell labels and integration scores |
| Spatial deformation and partial overlap · S10–13 | [robustness](robustness/) | Prediction arrays and performance by perturbation level |
| AB model ablations · S17–19 | [ablation](ablation/) | Label transfer, integration metrics and boundary F1 |

For S8 the compiled ARI table is in `data/figure2/metrics/ari_table_all_methods.csv`. See the [scoring notes](../docs/analysis.md) for interpretation.

## 1. Integration benchmark

### Export existing scores

From [benchmark/metrics](benchmark/metrics/), these two commands read the supplied CSV files without fitting models. The first creates a workbook with scores per dataset, their average and alternative weightings. The second summarizes heart injury separately in `results/heart_injury_archived/`.

```bash
python export_supplementary_table.py --archived
python score_heart_injury.py --archived
```

### Run spatial methods

From [benchmark/spatial](benchmark/spatial/), use one command per method in its own environment. The default runs all six datasets. To select a subset, append a comma-separated list such as `--datasets AB,AD`.

```bash
python run_tiscope.py --gpu 0
python run_nichecompass.py --gpu 0
python run_cast.py --gpu 0
python run_space.py --gpu 0
python run_adapter.py CellCharter --gpu 0
python run_adapter.py STAligner --gpu 0
python run_adapter.py BANKSY --gpu 0
```

Each method saves `results/<method>/adata_<key>.h5ad` with cell IDs, batch, ground truth, cluster labels and `X_embed`. The spatial runners and scoring scripts use the keys in the first column.

| Spatial and scoring key | Non-spatial input | Dataset |
| --- | --- | --- |
| `AB` | `AB` | Aging brain |
| `AD` | `AD` | Alzheimer’s disease mouse brain |
| `heart` | `heart` | Developing human heart |
| `RS` | `mouse_brain_RS` | Mouse brain RS |
| `tech2` | `mouse_brain_tech2` | Mouse brain across technologies |
| `Liulab_heart` | `Liulab_heart` | Heart injury, scored separately |

### Run non-spatial methods

From [benchmark/nonspatial](benchmark/nonspatial/), supply space-separated names. These five runners produce seven results because scGPT and Nicheformer each include zero-shot and fine-tuned variants. Keep the embedding and its cell annotation CSV together under `results/<method>/`.

```bash
datasets="AB AD heart mouse_brain_RS mouse_brain_tech2 Liulab_heart"
python run_pca.py --datasets $datasets
python run_scalex.py --datasets $datasets
python run_scarches.py --datasets $datasets
python run_scgpt.py --datasets $datasets
python run_nicheformer.py --datasets $datasets
```

Obtain pretrained inputs from the original providers. Paths are relative to `data/external/`.

* scGPT requires `args.json`, `best_model.pt` and `vocab.json` in `pretrained_weights/WholeHuman/`.
* Nicheformer requires `pretrained_weights/nicheformer.ckpt`, `nicheformer_reference_anndata/model.h5ad` and `iss_mean_script.npy`, `merfish_mean_script.npy` and `xenium_mean_script.npy` in `model_means/`.

### Score new runs

From [benchmark/metrics](benchmark/metrics/), score all methods in one evaluation environment.

```bash
python score_runs.py
python export_supplementary_table.py
python score_heart_injury.py
```

* The main benchmark uses five datasets and 14 methods. ARI and NMI use the saved clusters from the same run as the embedding. The non-spatial runners target the annotated class count when selecting Leiden resolution. See `results/*.raw.csv` for raw scores, `*.metric.csv` for scaled scores and `summary.metric.csv` for the five-dataset average.
* For a subset, use `python score_runs.py --datasets AB --methods TISCOPE CAST --out subset`. Scaling depends on which methods are present. The workbook expects the full set of datasets.
* Heart injury uses four batch metrics on the latent embedding and a 100-neighbor over-correction prevention score (OPS) on two-dimensional UMAP coordinates. Both use the combined structure and condition labels. This is the only dataset for which the benchmark explicitly computes UMAP. The results go to `results/heart_injury/`.

## 2. Spatial robustness

From [robustness](robustness/), prepare both section pairs once per dataset. Train TISCOPE and NicheCompass in their respective environments. Evaluate each saved model and combine the two tables.

```bash
python 01_prepare.py --dataset sagittal3
python 02_tiscope.py --dataset sagittal3 --experiment deformation
python 03_nichecompass.py --dataset sagittal3 --experiment deformation
python 04_evaluate.py --dataset sagittal3 --experiment deformation --source tiscope
python 04_evaluate.py --dataset sagittal3 --experiment deformation --source nichecompass
python 05_summary.py --dataset sagittal3 --experiment deformation
```

Repeat steps 2–5 with `partial` for partial overlap. Use `heart_merfish` for the other dataset. The file `results/<dataset>/<experiment>/metrics/combined_metrics.csv` reports transfer metrics for all query cells and the subset whose labels occur in both sections.

## 3. AB ablations

From [ablation](ablation/), train and project three variants with the supplied AB split. The inference experiment reuses the newly fitted full model. No separate AB checkpoint is required.

```bash
for variant in full_model training_wo_dng training_wo_recon
do
  python 01_train_variant.py --slug "$variant"
  python 02_project_query.py --slug "$variant"
done
python 03_inference_w_dng.py
python 04_label_transfer.py
python 05_integration_metrics.py
python 06_boundary.py
```

Step 4 writes `results/label_transfer_metrics.csv` for all four variants and `transfer.csv` for the three DNG comparison runs. Step 5 writes their raw integration metrics and group scores to `integration_raw.csv` and `integration.csv`. This separate ablation uses Louvain resolution search. Step 6 compares the full and no-reconstruction models at four neighborhood sizes and writes a two-sided paired Wilcoxon test across sections at k = 20 to `boundary_f1_pvalue.csv`.
