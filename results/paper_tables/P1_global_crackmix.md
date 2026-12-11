**Segmentation results on the CrackMix dataset (global accumulation)**

| Method | n | P (%) | IoU (%) | R (%) | F1 (%) |
|---|---|---|---|---|---|
| — Reported in DCMA-Net's paper (Yan et al., 2025; Table 5)† |  |  |  |  |  |
| UNet (Ronneberger et al., 2015) | † | 60.04 ± 0.83 | 49.23 ± 0.50 | 77.87 ± 0.91 | 67.80 ± 0.47 |
| SegNet (Badrinarayanan et al., 2017) | † | 60.59 ± 1.08 | 48.11 ± 0.54 | 73.30 ± 1.49 | 66.32 ± 0.51 |
| PSPNet (Zhao et al., 2017) | † | 57.58 ± 1.48 | 47.77 ± 0.24 | 74.05 ± 2.14 | 64.75 ± 0.24 |
| DeepLabV3 (Chen et al., 2018) | † | 59.97 ± 0.97 | 49.20 ± 0.38 | 76.65 ± 1.06 | 67.28 ± 0.43 |
| ResUNet++ (Jha et al., 2019) | † | 61.80 ± 1.55 | 49.85 ± 0.22 | 75.75 ± 1.64 | 68.04 ± 0.30 |
| AttenUNet (Oktay et al., 2018) | † | 62.46 ± 1.08 | 51.02 ± 0.57 | 77.63 ± 0.71 | 69.22 ± 0.44 |
| UNet++ (Zhou et al., 2018) | † | 66.90 ± 1.89 | 52.58 ± 0.35 | 74.89 ± 1.88 | 70.63 ± 0.34 |
| DeepCrack1 (Liu et al., 2019) | † | 66.78 ± 1.23 | 53.18 ± 0.31 | 75.68 ± 1.66 | 70.93 ± 0.10 |
| DeepCrack2 (Zou et al., 2018) | † | 69.59 ± 2.03 | 53.84 ± 0.66 | 73.58 ± 2.93 | 71.46 ± 0.37 |
| CrackSegNet (Ran et al., 2021) | † | 66.83 ± 3.30 | 51.41 ± 0.42 | 72.70 ± 3.87 | 69.50 ± 0.34 |
| RUCNet (Yu et al., 2022) | † | 67.86 ± 2.97 | 53.56 ± 0.66 | 74.77 ± 3.16 | 71.05 ± 0.50 |
| STRNet (Kang and Cha, 2022) | † | 61.64 ± 3.49 | 48.42 ± 0.47 | 73.75 ± 4.37 | 66.97 ± 0.66 |
| ADCNet (Yan et al., 2022) | † | 70.02 ± 0.71 | 57.09 ± 0.16 | 78.39 ± 0.92 | 73.96 ± 0.06 |
| TransMUNet (Tao et al., 2023) | † | 71.67 ± 1.64 | 56.47 ± 1.15 | 75.85 ± 2.77 | 73.66 ± 0.55 |
| CrackformerII (Liu et al., 2023) | † | 71.33 ± 1.25 | 56.90 ± 0.48 | 76.65 ± 1.71 | 73.87 ± 0.23 |
| DCMA-Net (Yan et al., 2025) | † | 71.97 ± 1.53 | 59.38 ± 0.11 | 79.84 ± 1.94 | 75.67 ± 0.07 |
| — Experiment I (original submission; single run; ORIG operating point) |  |  |  |  |  |
| CrackHRSA-Net (τ = 0.40, r = +0) | 1 | 74.20 | 60.80 | 77.09 | 75.62 |
| CrackHRSA-Net + flip-TTA (τ = 0.46, r = +0) | 1 | 74.41 | 61.18 | 77.48 | 75.91 |
| — Re-trained here under one protocol (C1 checkpoint, T_R1 frozen on validation; mean ± SD over n = 1/3 seeds (101, 202, 303)) |  |  |  |  |  |
| CrackHRSA-Net v2 (ours, final) | 3 | **79.79 ± 0.54** | **62.79 ± 0.18** | **74.67 ± 0.21** | **77.14 ± 0.14** |
| CrackHRSA-Net v1 (ours, before the v2 screening) | 1 | 79.33 | 60.82 | 72.27 | 75.63 |
| DCMA-Net (re-implemented) | 3 | 78.97 ± 0.48 | 61.15 ± 0.43 | 73.05 ± 1.00 | 75.89 ± 0.33 |
| DeepCrack (Liu et al.; re-impl.) | 1 | 75.70 | 55.72 | 67.85 | 71.56 |
| ConvNeXt V2 U-Net | 3 | 78.83 ± 0.43 | 60.88 ± 0.98 | 72.78 ± 1.31 | 75.68 ± 0.76 |
| SegFormer-B2 | 1 | 78.23 | 61.29 | 73.89 | 76.00 |

† As reported by Yan et al. (2025) with mean ± SD; their number of runs, binarisation threshold and metric aggregation are not stated and these models were not re-run here. Bold: best value within the re-trained group only. Re-trained rows: global pixel accumulation over the test set. Test set: 1168 crops of 544 × 384 (the same count as DCMA-Net's Table 1: 1168).
