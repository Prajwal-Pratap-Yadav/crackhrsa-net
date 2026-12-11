**Bridge models: the same architecture re-trained here vs. the value DCMA-Net's paper reports**

| Model | Dataset | Convention | n | P: ours vs reported (diff) | IoU | R | F1 |
|---|---|---|---|---|---|---|---|
| DCMA-Net (re-implemented) | DeepCrack | global | 3 | 89.72 ± 0.27 vs 62.07 (+27.65) | 68.90 ± 1.80 vs 57.12 (+11.78) | 74.81 ± 2.19 vs 89.84 (-15.03) | 81.57 ± 1.26 vs 73.41 (+8.16) |
| DCMA-Net (re-implemented) | DeepCrack | per-image | 3 | 87.83 ± 0.57 vs 62.07 (+25.76) | 69.13 ± 0.76 vs 57.12 (+12.01) | 77.55 ± 1.14 vs 89.84 (-12.29) | 82.36 ± 0.40 vs 73.41 (+8.95) |
| DCMA-Net (re-implemented) | CRACK500 | global | 3 | 76.77 ± 0.71 vs 75.60 (+1.17) | 61.21 ± 0.19 vs 59.84 (+1.37) | 75.14 ± 0.92 vs 75.68 (-0.54) | 75.94 ± 0.15 vs 75.64 (+0.30) |
| DCMA-Net (re-implemented) | CRACK500 | per-image | 3 | 78.71 ± 0.88 vs 75.60 (+3.11) | 61.08 ± 0.29 vs 59.84 (+1.24) | 75.70 ± 1.03 vs 75.68 (+0.02) | 77.17 ± 0.20 vs 75.64 (+1.53) |
| DCMA-Net (re-implemented) | CrackTree | global | 3 | 78.14 ± 1.15 vs 82.08 (-3.94) | 69.63 ± 0.61 vs 69.02 (+0.61) | 86.48 ± 0.47 vs 81.41 (+5.07) | 82.09 ± 0.43 vs 81.74 (+0.35) |
| DCMA-Net (re-implemented) | CrackTree | per-image | 3 | 80.49 ± 0.98 vs 82.08 (-1.59) | 71.86 ± 0.49 vs 69.02 (+2.84) | 86.85 ± 0.44 vs 81.41 (+5.44) | 83.54 ± 0.32 vs 81.74 (+1.80) |
| DCMA-Net (re-implemented) | CrackMix | global | 3 | 78.97 ± 0.48 vs 71.97 (+7.00) | 61.15 ± 0.43 vs 59.38 (+1.77) | 73.05 ± 1.00 vs 79.84 (-6.79) | 75.89 ± 0.33 vs 75.67 (+0.22) |
| DCMA-Net (re-implemented) | CrackMix | per-image | 3 | 80.53 ± 0.70 vs 71.97 (+8.56) | 62.83 ± 0.35 vs 59.38 (+3.45) | 76.47 ± 0.93 vs 79.84 (-3.37) | 78.44 ± 0.15 vs 75.67 (+2.77) |
| DeepCrack (Liu et al.; re-impl.) | DeepCrack | global | 1 | 88.42 vs 59.99 (+28.43) | 67.47 vs 54.65 (+12.82) | 74.01 vs 89.41 (-15.40) | 80.57 vs 71.77 (+8.80) |
| DeepCrack (Liu et al.; re-impl.) | DeepCrack | per-image | 1 | 86.18 vs 59.99 (+26.19) | 65.64 vs 54.65 (+10.99) | 74.43 vs 89.41 (-14.98) | 79.88 vs 71.77 (+8.11) |
| DeepCrack (Liu et al.; re-impl.) | CRACK500 | global | 1 | 74.15 vs 70.55 (+3.60) | 58.79 vs 58.24 (+0.55) | 73.94 vs 78.34 (-4.40) | 74.05 vs 74.18 (-0.13) |
| DeepCrack (Liu et al.; re-impl.) | CRACK500 | per-image | 1 | 75.22 vs 70.55 (+4.67) | 58.48 vs 58.24 (+0.24) | 74.59 vs 78.34 (-3.75) | 74.91 vs 74.18 (+0.73) |
| DeepCrack (Liu et al.; re-impl.) | CrackTree | global | 1 | 74.59 vs 76.61 (-2.02) | 63.82 vs 61.25 (+2.57) | 81.54 vs 75.73 (+5.81) | 77.91 vs 76.16 (+1.75) |
| DeepCrack (Liu et al.; re-impl.) | CrackTree | per-image | 1 | 75.33 vs 76.61 (-1.28) | 64.34 vs 61.25 (+3.09) | 81.29 vs 75.73 (+5.56) | 78.20 vs 76.16 (+2.04) |
| DeepCrack (Liu et al.; re-impl.) | CrackMix | global | 1 | 75.70 vs 66.78 (+8.92) | 55.72 vs 53.18 (+2.54) | 67.85 vs 75.68 (-7.83) | 71.56 vs 70.93 (+0.63) |
| DeepCrack (Liu et al.; re-impl.) | CrackMix | per-image | 1 | 74.65 vs 66.78 (+7.87) | 54.77 vs 53.18 (+1.59) | 70.62 vs 75.68 (-5.06) | 72.58 vs 70.93 (+1.65) |

A difference shared by all bridge models on a dataset is a protocol offset, not a model effect.
