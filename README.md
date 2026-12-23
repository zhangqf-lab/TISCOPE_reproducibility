# TISCOPE reproducibility

This repository will host the scripts and notebooks for reproducing the main analyses in the TISCOPE study.

**December 17, 2026** — We are organizing the code and documentation and will upload them in stages over the coming weeks, through December 31, 2026.

Install TISCOPE 0.1.0 separately from [the software repository](https://github.com/zhangqf-lab/TISCOPE#installation) using the GitHub source instructions.

## Planned repository structure

The analyses are organized by main figure, with related supplementary analyses in the corresponding figure folders.

| Directory | Contents |
| --- | --- |
| `figure1/` | Model architecture and workflow overview |
| `figure2/` | Spatial omics integration benchmarks |
| `figure3/` | Online integration, label transfer and runtime benchmarks |
| `figure4/` | Tissue modules and cell communication in mouse colitis |
| `figure5/` | Mouse brain atlas construction and glioblastoma analysis |
| `figure6/` | Human pan-cancer atlas and masked training workflow |
| `docs/` | Environment setup and data inventory |
| `tools/` | Utility scripts |

## Model checkpoints and latent embeddings

Download the paired model checkpoints, latent embeddings and ordered gene lists from [AaronNing/TISCOPE on Hugging Face](https://huggingface.co/AaronNing/TISCOPE).

- [Figure 5 · Mouse brain atlas](https://huggingface.co/AaronNing/TISCOPE/tree/main/figure5)
- [Figure 6 · Human pan-cancer atlas](https://huggingface.co/AaronNing/TISCOPE/tree/main/figure6)

The reproduction datasets will be distributed separately.
