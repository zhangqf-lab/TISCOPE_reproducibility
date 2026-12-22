# Environments and source attribution

The analyses span several environments. The following versions are reference points from the project setups. They do not form a single tested lockfile.

## Standard TISCOPE and plots

Use a Python environment compatible with the target accelerator. Install the standard package from the [TISCOPE software repository](https://github.com/zhangqf-lab/TISCOPE). These workflows target TISCOPE 0.1.0, which adds the `beta` argument to `TISCOPE_integration` and uses per-slice spatial projection. An observed setup used Python 3.11, torch 2.8.0+cu126, torch-geometric 2.6.1 and pyg-lib 0.5.0 for that PyTorch/CUDA combination. Choose compatible PyTorch, PyG and neighbor-sampling wheels for the machine before installing TISCOPE.

```bash
python -m pip install "git+https://github.com/zhangqf-lab/TISCOPE.git"
python -c "import tiscope; print(tiscope.__version__)"  # Expected 0.1.0
python -m pip install h5py leidenalg louvain igraph pyyaml plottable openpyxl jupyterlab ipykernel adjustText natsort pycirclize
```

Observed scientific packages include NumPy 2.1.2, pandas 2.3.2, SciPy 1.16.2, scikit-learn 1.7.2, Scanpy 1.11.4, AnnData 0.12.2, Squidpy 1.6.5, BBKNN 1.6.0, h5py 3.14.0, igraph 0.11.9, leidenalg 0.10.2 and louvain 0.8.2. Use pandas 2.x for the analysis notebooks. Some scripts rely on version-specific Scanpy or Squidpy functions. Fonts may be substituted if Helvetica is unavailable.

## Method-specific requirements

| Workflow | Environment notes |
| --- | --- |
| Integration metrics | scib-metrics 0.5.6, Scanpy, scikit-learn, JAX, PyTorch and graph-clustering libraries. GPU acceleration through rapids-singlecell is optional for the shared metric function. |
| NicheCompass | The project used NicheCompass 0.2.3. Install the PyG stack required by that environment, Scanpy and Squidpy. Gene programs and orthologs are under `data/nichecompass`. |
| CAST | Use CAST with CAST_MARK and its corresponding PyTorch and DGL dependencies. |
| BANKSY, STAligner, CellCharter | Use method-specific environments. The first two have local source adapters. Relevant dependencies include harmonypy, scikit-misc, torch-geometric, torch-sparse, hnswlib or annoy as required by the implementation. CellCharter uses scvi-tools. |
| SCALEX | An RNA workflow adapted from SCALEX 1.0.7 is under `figure3/projection/SCALEX`. Both figures use this copy. Install compatible AnnData, Scanpy and PyTorch packages. |
| scArches | An observed environment included scArches 0.6.1 and scvi-tools 1.3.3. Use compatible Lightning and PyTorch builds. |
| scGPT and Nicheformer | Use each project's own Python environment, tokenizer, training dependencies and pretrained inputs. The Nicheformer runner imports its fine-tuning module. The Figure 2 guide lists expected paths. |
| Colitis, mouse atlas and pan-cancer analysis | In addition to the plotting packages, some notebooks use GSEApy, networkx, statsmodels, joblib, PyCirclize or other plotting libraries. Enrichr steps require a network connection and submit gene lists to the service. |
| Pan-cancer training | Run scripts from `figure6/training` so that the local `tiscope` package supplies the feature-mask and graph-cache functions. Restart the interpreter when changing between implementations. |

## R notebooks and communication analysis

Use R with IRkernel. The analysis uses CellChat with the mouse database and smoothData, future.apply, ggplot2, patchwork, Matrix, dplyr, reshape2, cowplot, rafalib, ComplexHeatmap, circlize, pheatmap, psych, ggpubr, rstatix, data.table, ggrepel, readr, plyr and gridBase. CellChat internal functions and serialized S4 objects depend on the installed release. The scripts parse without loading these analysis libraries. Successful parsing does not establish binary or package compatibility.

## Credits

The standard TISCOPE source carries its [original license](https://github.com/zhangqf-lab/TISCOPE/blob/main/LICENSE). The [license for the masked variant](../figure6/training/tiscope/LICENSE) is included with the Figure 6 code. The [SCALEX license](../figure3/projection/SCALEX/LICENSE) is included separately. The comparison workflows incorporate BANKSY, STAligner, SPACE and HLCA label-transfer routines and a modified CellChat calculation. Preserve upstream attribution. The TISCOPE license covers the indicated package. Third-party code, data and pretrained weights remain subject to their respective terms.
