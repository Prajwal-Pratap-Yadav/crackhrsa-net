**Segmentation results on the CRACK500 dataset (global accumulation)**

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
| CrackHRSA-Net (τ = 0.50, r = +0) | 1 | 76.74 | 61.75 | 75.96 | 76.35 |
| CrackHRSA-Net + flip-TTA (τ = 0.48, r = +0) | 1 | 76.84 | 61.91 | 76.12 | 76.48 |
| — Re-trained here under one protocol (C1 checkpoint, T_R1 frozen on validation; mean ± SD over n = 1/3 seeds (101, 202, 303)) |  |  |  |  |  |
| CrackHRSA-Net v2 (ours, final) | 3 | 78.48 ± 0.38 | 61.07 ± 0.64 | 73.36 ± 1.26 | 75.83 ± 0.50 |
| CrackHRSA-Net v1 (ours, before the v2 screening) | 3 | 76.95 ± 0.66 | 61.81 ± 0.45 | **75.86 ± 0.17** | 76.40 ± 0.34 |
| DCMA-Net (re-implemented) | 3 | 76.77 ± 0.71 | 61.21 ± 0.19 | 75.14 ± 0.92 | 75.94 ± 0.15 |
| DeepCrack (Liu et al.; re-impl.) | 1 | 74.15 | 58.79 | 73.94 | 74.05 |
| ConvNeXt V2 U-Net | 3 | 78.54 ± 0.49 | **61.98 ± 1.26** | 74.63 ± 2.25 | **76.52 ± 0.96** |
| SegFormer-B2 | 1 | **79.35** | 61.63 | 73.40 | 76.26 |

† As reported by Yan et al. (2025) with mean ± SD; their number of runs, binarisation threshold and metric aggregation are not stated and these models were not re-run here. Bold: best value within the re-trained group only. Re-trained rows: global pixel accumulation over the test set. Test set: 725 crops of 544 × 384 (the same count as DCMA-Net's Table 1: 725). Runs that reached their epoch cap are the registered repeats with a 1.5x cap: DeepCrack (Liu et al.; re-impl.).
