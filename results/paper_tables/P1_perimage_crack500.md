**Segmentation results on the CRACK500 dataset (per-image means)**

| Method | n | P (%) | IoU (%) | R (%) | F1 (%) |
|---|---|---|---|---|---|
| — Reported in DCMA-Net's paper (Yan et al., 2025; Table 3)† |  |  |  |  |  |
| UNet (Ronneberger et al., 2015) | † | 64.91 ± 2.17 | 53.56 ± 0.34 | 77.30 ± 2.94 | 70.51 ± 0.25 |
| SegNet (Badrinarayanan et al., 2017) | † | 67.82 ± 1.28 | 55.12 ± 1.48 | 76.19 ± 1.65 | 71.76 ± 1.18 |
| PSPNet (Zhao et al., 2017) | † | 67.92 ± 1.04 | 56.76 ± 0.32 | 79.25 ± 0.76 | 73.14 ± 0.29 |
| DeepLabV3 (Chen et al., 2018) | † | 68.16 ± 0.93 | 56.41 ± 0.48 | 77.98 ± 0.86 | 72.73 ± 0.38 |
| ResUNet++ (Jha et al., 2019) | † | 71.35 ± 0.66 | 55.72 ± 1.13 | 73.44 ± 2.68 | 72.35 ± 0.94 |
| AttenUNet (Oktay et al., 2018) | † | 68.61 ± 2.09 | 57.03 ± 0.99 | 78.71 ± 2.01 | 73.28 ± 0.79 |
| UNet++ (Zhou et al., 2018) | † | 68.58 ± 0.62 | 57.15 ± 0.15 | 79.03 ± 0.81 | 73.43 ± 0.09 |
| DeepCrack1 (Liu et al., 2019) | † | 70.55 ± 2.23 | 58.24 ± 0.18 | 78.34 ± 2.92 | 74.18 ± 0.12 |
| DeepCrack2 (Zou et al., 2018) | † | 72.50 ± 2.15 | 58.27 ± 0.46 | 76.20 ± 2.02 | 74.27 ± 0.39 |
| CrackSegNet (Ran et al., 2021) | † | 71.43 ± 1.24 | 57.40 ± 0.28 | 76.05 ± 1.66 | 73.65 ± 0.22 |
| RUCNet (Yu et al., 2022) | † | 70.45 ± 1.23 | 55.76 ± 0.56 | 74.76 ± 1.02 | 72.53 ± 0.38 |
| STRNet (Kang and Cha, 2022) | † | 69.71 ± 1.60 | 56.42 ± 1.81 | 76.03 ± 1.50 | 72.73 ± 1.44 |
| ADCNet (Yan et al., 2022) | † | 73.05 ± 1.93 | 58.61 ± 0.20 | 76.36 ± 2.02 | 74.63 ± 0.12 |
| TransMUNet (Tao et al., 2023) | † | 74.56 ± 1.31 | 58.83 ± 0.20 | 75.15 ± 1.60 | 74.84 ± 0.15 |
| CrackformerII (Liu et al., 2023) | † | 71.31 ± 0.89 | 57.84 ± 0.82 | 77.25 ± 0.73 | 74.16 ± 0.48 |
| DCMA-Net (Yan et al., 2025) | † | 75.60 ± 0.33 | 59.84 ± 0.25 | 75.68 ± 0.64 | 75.64 ± 0.15 |
| — Experiment I (original submission; single run; ORIG operating point) |  |  |  |  |  |
| CrackHRSA-Net (Experiment I checkpoint and cell, per-image convention) | 1 | 79.30 | 61.58 | 76.29 | 77.77 |
| — Re-trained here under one protocol (C1 checkpoint, T_R1 frozen on validation; mean ± SD over n = 1/3 seeds (101, 202, 303)) |  |  |  |  |  |
| CrackHRSA-Net v2 (ours, final) | 3 | 80.71 ± 0.56 | 60.66 ± 0.75 | 73.68 ± 1.30 | 77.03 ± 0.45 |
| CrackHRSA-Net v1 (ours, before the v2 screening) | 3 | 79.29 ± 0.32 | 61.56 ± 0.51 | **76.13 ± 0.17** | **77.68 ± 0.24** |
| DCMA-Net (re-implemented) | 3 | 78.71 ± 0.88 | 61.08 ± 0.29 | 75.70 ± 1.03 | 77.17 ± 0.20 |
| DeepCrack (Liu et al.; re-impl.) | 1 | 75.22 | 58.48 | 74.59 | 74.91 |
| ConvNeXt V2 U-Net | 3 | 80.46 ± 0.81 | **61.70 ± 1.51** | 75.08 ± 2.44 | 77.66 ± 0.93 |
| SegFormer-B2 | 1 | **81.19** | 61.34 | 73.73 | 77.28 |

† As reported by Yan et al. (2025) with mean ± SD; their number of runs, binarisation threshold and metric aggregation are not stated and these models were not re-run here. Bold: best value within the re-trained group only. Re-trained rows: per-image means of P, R and IoU; F1 = 2PR/(P+R) of the means. Test set: 725 crops of 544 × 384 (the same count as DCMA-Net's Table 1: 725). Runs that reached their epoch cap are the registered repeats with a 1.5x cap: DeepCrack (Liu et al.; re-impl.).
