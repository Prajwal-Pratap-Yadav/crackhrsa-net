**Segmentation results on the DeepCrack dataset (per-image means)**

| Method | n | P (%) | IoU (%) | R (%) | F1 (%) |
|---|---|---|---|---|---|
| — Reported in DCMA-Net's paper (Yan et al., 2025; Table 2)† |  |  |  |  |  |
| UNet (Ronneberger et al., 2015) | † | 57.38 ± 1.04 | 51.90 ± 1.26 | 89.34 ± 0.81 | 69.88 ± 0.97 |
| SegNet (Badrinarayanan et al., 2017) | † | 59.11 ± 0.39 | 53.41 ± 0.06 | 88.75 ± 0.60 | 70.96 ± 0.15 |
| PSPNet (Zhao et al., 2017) | † | 59.11 ± 1.16 | 53.25 ± 0.92 | 87.95 ± 2.59 | 70.68 ± 0.68 |
| DeepLabV3 (Chen et al., 2018) | † | 58.56 ± 1.14 | 52.88 ± 1.21 | 88.64 ± 2.33 | 70.51 ± 0.89 |
| ResUNet++ (Jha et al., 2019) | † | 60.13 ± 0.81 | 53.72 ± 0.80 | 87.10 ± 1.32 | 71.14 ± 0.54 |
| AttenUNet (Oktay et al., 2018) | † | 60.12 ± 1.06 | 52.91 ± 0.77 | 86.56 ± 2.09 | 70.94 ± 0.52 |
| UNet++ (Zhou et al., 2018) | † | 60.15 ± 1.15 | 53.74 ± 0.29 | 87.63 ± 1.95 | 71.31 ± 0.20 |
| DeepCrack1 (Liu et al., 2019) | † | 59.99 ± 1.85 | 54.65 ± 1.17 | 89.41 ± 1.69 | 71.77 ± 0.92 |
| DeepCrack2 (Zou et al., 2018) | † | 60.37 ± 0.31 | 55.10 ± 0.72 | 89.55 ± 1.77 | 72.11 ± 0.41 |
| CrackSegNet (Ran et al., 2021) | † | 59.71 ± 0.34 | 53.59 ± 0.19 | 87.95 ± 0.77 | 71.13 ± 0.09 |
| RUCNet (Yu et al., 2022) | † | 58.63 ± 1.32 | 53.33 ± 1.23 | 88.40 ± 0.86 | 70.49 ± 0.93 |
| STRNet (Kang and Cha, 2022) | † | 58.53 ± 0.66 | 52.39 ± 1.07 | 88.14 ± 1.85 | 70.34 ± 0.62 |
| ADCNet (Yan et al., 2022) | † | 60.33 ± 0.80 | 54.72 ± 0.33 | 89.13 ± 1.92 | 71.94 ± 0.11 |
| TransMUNet (Tao et al., 2023) | † | 61.36 ± 0.72 | 56.04 ± 0.21 | 88.99 ± 1.53 | 72.63 ± 0.15 |
| CrackformerII (Liu et al., 2023) | † | 60.62 ± 1.27 | 55.64 ± 0.37 | 89.37 ± 1.35 | 72.22 ± 0.46 |
| DCMA-Net (Yan et al., 2025) | † | 62.07 ± 0.63 | 57.12 ± 0.25 | 89.84 ± 0.93 | 73.41 ± 0.18 |
| — Experiment I (original submission; single run; ORIG operating point) |  |  |  |  |  |
| CrackHRSA-Net (Experiment I checkpoint and cell, per-image convention) | 1 | 69.44 | 65.06 | 93.17 | 79.57 |
| — Re-trained here under one protocol (C1 checkpoint, T_R1 frozen on validation; mean ± SD over n = 1/3 seeds (101, 202, 303)) |  |  |  |  |  |
| CrackHRSA-Net v2 (ours, final) | 3 | 86.98 ± 0.58 | 71.30 ± 0.58 | **81.05 ± 1.21** | 83.90 ± 0.39 |
| CrackHRSA-Net v1 (ours, before the v2 screening) | 3 | 87.24 ± 0.09 | **71.47 ± 0.55** | 80.98 ± 0.70 | **83.99 ± 0.36** |
| DCMA-Net (re-implemented) | 3 | 87.83 ± 0.57 | 69.13 ± 0.76 | 77.55 ± 1.14 | 82.36 ± 0.40 |
| DeepCrack (Liu et al.; re-impl.) | 1 | 86.18 | 65.64 | 74.43 | 79.88 |
| ConvNeXt V2 U-Net | 3 | 87.36 ± 0.56 | 70.24 ± 0.91 | 79.26 ± 1.58 | 83.10 ± 0.61 |
| SegFormer-B2 | 1 | **88.31** | 70.25 | 78.36 | 83.04 |

† As reported by Yan et al. (2025) with mean ± SD; their number of runs, binarisation threshold and metric aggregation are not stated and these models were not re-run here. Bold: best value within the re-trained group only. Re-trained rows: per-image means of P, R and IoU; F1 = 2PR/(P+R) of the means. Test set: 237 crops of 544 × 384 (the same count as DCMA-Net's Table 1: 237). Runs that reached their epoch cap are the registered repeats with a 1.5x cap: DCMA-Net (re-implemented), DeepCrack (Liu et al.; re-impl.).
