# CrackHRSA-Net

**Thin Cracks Need Full Resolution: CrackHRSA-Net and a Pre-Registered Re-Evaluation of Pavement Crack Segmentation**

Research code, pre-registration records, experimental configurations, result tables, and reproducibility artifacts for the work by **Prajwal Pratap Yadav, Esha Pramanick, and Aleena Swetapadma**.

> **Manuscript status:** submitted. This repository does not currently identify a publication venue, DOI, or final bibliographic record.

## Overview

Pavement-crack segmentation is sensitive to the width and continuity of thin crack structures. CrackHRSA-Net addresses this by combining a ConvNeXt V2-Tiny encoder and a boundary-gated decoder with a parallel high-resolution pathway. The final v2 configuration widens the high-resolution pathway to 48 channels; the pathway preserves stride-1 and stride-2 features for fusion with the decoder output.

The accompanying study re-evaluates six model families under a shared experimental protocol on four pavement-crack datasets:

- DeepCrack
- CRACK500
- CrackTree
- CrackMix

The evaluated models include CrackHRSA-Net v1 and v2, a DCMA-Net re-implementation, ConvNeXt V2 U-Net, SegFormer-B2, and DeepCrack. The protocol records validation-selected operating points, multiple random seeds where available, photograph-level evaluation, cross-dataset tests, corruption tests, ablations, and statistical analysis.

## Main benchmark

**Global F1-score (%)**, using the C1 checkpoint and the T_R1 operating point selected on validation data. The table below includes methods with three reported seeds (101, 202, 303); values are mean ± standard deviation.

| Model | DeepCrack | CRACK500 | CrackTree | CrackMix |
|---|---:|---:|---:|---:|
| **CrackHRSA-Net v2** | **83.54 ± 0.59** | 75.83 ± 0.50 | **82.77 ± 0.28** | **77.14 ± 0.14** |
| DCMA-Net (re-implemented) | 81.57 ± 1.26 | 75.94 ± 0.15 | 82.09 ± 0.43 | 75.89 ± 0.33 |
| ConvNeXt V2 U-Net | 82.56 ± 1.31 | **76.52 ± 0.96** | 72.94 ± 0.65 | 75.68 ± 0.76 |

These are values recorded in the repository's generated result artifacts, not results independently rerun as part of this repository cleanup. Other evaluated baselines have one reported seed in the corresponding summary and are therefore not included in this three-seed comparison. Both global and per-image metrics are retained in the result tables.

See [the results guide](docs/results.md) for source files, metric conventions, and comparability notes.

## Repository map

| Path | Contents |
|---|---|
| `src/` | Model definitions, training, evaluation, data preparation, queue, and analysis utilities |
| `src/legacy/` | Earlier Experiment I/II scripts retained for provenance |
| `configs/prereg/` | Frozen pre-registration, dated amendments, selection records, and hash registry |
| `configs/queue/` | Registered job specifications and queue state |
| `data/` | Dataset split/crop indexes, reconstruction metadata, and external-set index; **not raw images** |
| `results/tables/` | Experiment tables (CSV) |
| `results/paper_tables/` | Publication-ready CSV, Markdown, and LaTeX tables |
| `results/final_metrics.csv` | Per-run metrics table |
| `notebooks/phase3_runall_notebook.ipynb` | Kaggle Phase-3 run notebook |
| `notebook_blocks/` | Python exports of notebook code blocks |
| `environment/` | Captured package, system, and GPU environment information |
| `checkpoints/checkpoints_manifest.csv` | Names, sizes, and SHA-256 hashes of retained checkpoint files; weights are not included |
| `tools/` | Architecture figure and model-cost utilities |
| `archives/` | Original source bundle retained as a provenance snapshot |

The full uploaded bundle is preserved at [archives/crackhrsa-net_code_2026-12-11.zip](archives/crackhrsa-net_code_2026-12-11.zip). It contains additional run-level records, worker/session logs, and the historical Experiment I/II notebook. The historical notebook is intentionally not expanded into the browsable tree: its own README warns that Blocks 18 and 99 delete persisted results and checkpoints. Do not execute that notebook.

## Reproducibility

The recorded Phase-3 experiments ran in a Kaggle environment with two NVIDIA T4 GPUs, four CPU cores, 30 GB RAM, Python 3.13.16, PyTorch 2.11.0+cu130, and CUDA 13.0. The project README records 116 training runs and approximately 339 T4 GPU-hours. These are experiment-environment records, not a claim that the current GitHub workflow re-runs the full training study.

The implementation is **Kaggle-oriented**, not currently packaged as a platform-independent Python library. Several scripts use Kaggle working/input paths and the persistent filesystem. See:

- [Reproduction instructions](docs/reproducibility.md)
- [Pre-registration and amendments](docs/pre_registration.md)
- [Captured environment](environment/README.md)

The main execution notebook expects the original persistent Kaggle workspace and the required Kaggle dataset inputs. Dataset images and trained checkpoint weights are not included in this repository. Dataset access and redistribution remain subject to each dataset's own terms.

## Quick start

1. Review [the reproduction guide](docs/reproducibility.md) and the dataset requirements before launching a run.
2. Provision the documented Kaggle environment and attach the required benchmark inputs.
3. Place the phase-3 scripts in the persistent script directory as described in the guide.
4. Run `src/build_data.py` to rebuild the crop indexes and then use `notebooks/phase3_runall_notebook.ipynb` for the registered multi-session workflow.

Do not assume that `pip install -r requirements.txt` alone recreates the original CUDA environment. Install a PyTorch/torchvision build compatible with the selected accelerator, then reconcile the remaining pinned dependencies with [the recorded environment](environment/pip_freeze.txt).

## Citation

The citation metadata is maintained in [CITATION.cff](CITATION.cff). The manuscript is currently marked as submitted; update the citation metadata when the publication details are finalized.

## License and data

The repository code is distributed under the MIT License; see [LICENSE](LICENSE). This does not change the licenses or terms governing third-party datasets, pretrained weights, or other externally sourced assets.
