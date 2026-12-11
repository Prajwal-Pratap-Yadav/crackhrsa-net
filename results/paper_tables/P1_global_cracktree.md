**Segmentation results on the CrackTree dataset (global accumulation)**

| Method | n | P (%) | IoU (%) | R (%) | F1 (%) |
|---|---|---|---|---|---|
| — Reported in DCMA-Net's paper (Yan et al., 2025; Table 4)† |  |  |  |  |  |
| UNet (Ronneberger et al., 2015) | † | 80.77 ± 0.78 | 63.40 ± 1.21 | 75.38 ± 2.30 | 77.96 ± 0.86 |
| SegNet (Badrinarayanan et al., 2017) | † | 67.94 ± 0.91 | 52.11 ± 0.93 | 70.17 ± 1.28 | 69.03 ± 0.74 |
| PSPNet (Zhao et al., 2017) | † | 22.51 ± 0.15 | 18.08 ± 0.01 | 56.72 ± 0.38 | 32.23 ± 0.09 |
| DeepLabV3 (Chen et al., 2018) | † | 47.28 ± 0.66 | 41.02 ± 0.30 | 76.05 ± 0.74 | 58.30 ± 0.30 |
| ResUNet++ (Jha et al., 2019) | † | 78.75 ± 1.53 | 64.93 ± 0.44 | 78.96 ± 0.96 | 78.84 ± 0.37 |
| AttenUNet (Oktay et al., 2018) | † | 81.12 ± 0.72 | 65.30 ± 0.92 | 77.52 ± 1.18 | 79.28 ± 0.60 |
| UNet++ (Zhou et al., 2018) | † | 82.43 ± 0.12 | 65.94 ± 0.37 | 77.36 ± 0.42 | 79.82 ± 0.26 |
| DeepCrack1 (Liu et al., 2019) | † | 76.61 ± 1.13 | 61.25 ± 0.27 | 75.73 ± 0.80 | 76.16 ± 0.16 |
| DeepCrack2 (Zou et al., 2018) | † | 79.56 ± 0.81 | 62.35 ± 0.78 | 74.75 ± 1.26 | 77.07 ± 0.53 |
| CrackSegNet (Ran et al., 2021) | † | 77.99 ± 0.78 | 61.01 ± 0.69 | 74.08 ± 0.64 | 75.98 ± 0.48 |
| RUCNet (Yu et al., 2022) | † | 80.66 ± 0.21 | 66.40 ± 0.50 | 79.18 ± 0.88 | 79.91 ± 0.35 |
| STRNet (Kang and Cha, 2022) | † | 75.75 ± 2.36 | 60.34 ± 1.54 | 75.21 ± 2.33 | 75.44 ± 1.15 |
| ADCNet (Yan et al., 2022) | † | 80.67 ± 0.25 | 66.41 ± 0.81 | 79.18 ± 0.74 | 79.92 ± 0.49 |
| TransMUNet (Tao et al., 2023) | † | 80.07 ± 0.71 | 66.72 ± 0.50 | 80.03 ± 1.33 | 80.04 ± 0.33 |
| CrackformerII (Liu et al., 2023) | † | 80.83 ± 0.76 | 67.43 ± 0.60 | 80.18 ± 0.07 | 80.50 ± 0.41 |
| DCMA-Net (Yan et al., 2025) | † | 82.08 ± 0.28 | 69.02 ± 0.42 | 81.41 ± 0.27 | 81.74 ± 0.26 |
| — Experiment I (original submission; single run; ORIG operating point) |  |  |  |  |  |
| CrackHRSA-Net (τ = 0.20, r = +0) | 1 | 75.89 | 68.11 | 86.92 | 81.03 |
| CrackHRSA-Net + flip-TTA (τ = 0.48, r = +0) | 1 | 77.24 | 69.67 | 87.66 | 82.12 |
| — Re-trained here under one protocol (C1 checkpoint, T_R1 frozen on validation; mean ± SD over n = 1/3 seeds (101, 202, 303)) |  |  |  |  |  |
| CrackHRSA-Net v2 (ours, final) | 3 | **81.70 ± 1.28** | **70.60 ± 0.40** | 83.89 ± 0.85 | **82.77 ± 0.28** |
| CrackHRSA-Net v1 (ours, before the v2 screening) | 1 | 80.27 | 69.98 | 84.52 | 82.34 |
| DCMA-Net (re-implemented) | 3 | 78.14 ± 1.15 | 69.63 ± 0.61 | **86.48 ± 0.47** | 82.09 ± 0.43 |
| DeepCrack (Liu et al.; re-impl.) | 1 | 74.59 | 63.82 | 81.54 | 77.91 |
| ConvNeXt V2 U-Net | 3 | 68.40 ± 0.51 | 57.41 ± 0.81 | 78.13 ± 0.98 | 72.94 ± 0.65 |
| SegFormer-B2 | 1 | 41.44 | 36.12 | 73.80 | 53.07 |

† As reported by Yan et al. (2025) with mean ± SD; their number of runs, binarisation threshold and metric aggregation are not stated and these models were not re-run here. Bold: best value within the re-trained group only. Re-trained rows: global pixel accumulation over the test set. Test set: 206 crops of 544 × 384 (the same count as DCMA-Net's Table 1: 206). Runs that reached their epoch cap are the registered repeats with a 1.5x cap: ConvNeXt V2 U-Net, DCMA-Net (re-implemented), DeepCrack (Liu et al.; re-impl.).
