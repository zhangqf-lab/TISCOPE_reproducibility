# Figure 3 · Online integration

## Published projections

Run from `projection` in a Scanpy environment. The default uses stored embeddings and annotations. Label transfer runs on these embeddings. SCALEX on AD may require rebuilding a missing UMAP.

```bash
python run_projection_metrics.py --source published --datasets AB AD
python plot_disease.py
```

* 3a, 3d–e and S14 use the four method-specific views in `data/figure3/transfer`. The outputs include F1, accuracy, ARI, NMI, confusion matrices and UMAPs under `projection_metrics/published`.
* AB uses 4 and 24 weeks for reference and 90 weeks for query. The archived NicheCompass object includes extra cells and is explicitly subset by identifier. AD uses control versus disease sections. Transfer uses 20 distance-weighted neighbors.
* S15–16 use stored disease projections and OPS tables in `data/figure3/clinical`. The complete disease-specific model reruns are outside this workflow.

For 3b–c, run `python 09_plot_ab_ad.py` and `python 06_plot_scalability.py` from `runtime` to plot the original timings.

## Refit and evaluate

From `projection` run both preprocessors, then use the TISCOPE, NicheCompass, SCALEX and scArches environments for their respective commands. Switch back to the evaluation environment for the last command. Leave optional seed overrides unset for the paths used below.

```bash
python preprocess_AB.py
python preprocess_AD.py
python 02_tiscope_pipeline.py --config configs/AB.yaml --gpu 0
python 02_tiscope_pipeline.py --config configs/AD.yaml --gpu 0
python 03_nichecompass_pipeline.py --config configs/AB.yaml --gpu 0
python 03_nichecompass_pipeline.py --config configs/AD.yaml --gpu 0
python run_scalex.py
python run_scalex_ad.py
python run_scarches.py
python run_scarches_ad.py
python run_projection_metrics.py --source rerun --datasets AB AD
```

Fresh outputs live in `results` and `projection_metrics/rerun`. The historical scArches views have regenerated numeric cell IDs. Their embeddings, labels and split roles are evaluated within each file. Do not join these numeric IDs to other methods. Fresh scArches exports preserve source cell identifiers.

## Optional timing reruns

From `runtime`, run `python 01_split_data.py` to create the five incoming blocks and the 19-batch initial reference. Default assignments come from `data/figure3/split_batches.json`. A seed requests a different split. For AB and AD, first prepare the two projection inputs above.

```bash
python measure.py tiscope scale
python measure.py nichecompass scale
python measure.py tiscope AB
python measure.py nichecompass AB
python measure.py tiscope AD
python measure.py nichecompass AD
python 06_plot_scalability.py --results-dir results/scalability --out-dir figures/rerun
python 09_plot_ab_ad.py --results-dir results/ab_ad --out-dir figures/rerun
```

Use the method-specific environments. The current timer covers the mapping call, which may include neighbor construction, UMAP and writing output. Compute hardware, preprocessing, caching and software versions affect timing. Keep independently measured wall times separate from historical timings.
