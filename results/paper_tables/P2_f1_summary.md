**F1-score (%) on the four datasets**

| Method | n | DeepCrack | CRACK500 | CrackTree | CrackMix |
|---|---|---|---|---|---|
| DCMA-Net, reported† | † | 73.41 ± 0.18 | 75.64 ± 0.15 | 81.74 ± 0.26 | 75.67 ± 0.07 |
| best other method, reported† (name) | † | 72.63 (TransMUNet) | 74.84 (TransMUNet) | 80.50 (CrackformerII) | 73.96 (ADCNet) |
| CrackHRSA-Net, Experiment I (single run, ORIG) | 1 | 80.91 | 76.35 | 81.03 | 75.62 |
| CrackHRSA-Net v2 (ours, final) — re-trained, global | 3 | 83.54 ± 0.59 | 75.83 ± 0.50 | 82.77 ± 0.28 | 77.14 ± 0.14 |
| CrackHRSA-Net v1 (ours, before the v2 screening) — re-trained, global | 1/3 | 83.37 ± 0.35 | 76.40 ± 0.34 | 82.34 | 75.63 |
| DCMA-Net (re-implemented) — re-trained, global | 3 | 81.57 ± 1.26 | 75.94 ± 0.15 | 82.09 ± 0.43 | 75.89 ± 0.33 |
| DeepCrack (Liu et al.; re-impl.) — re-trained, global | 1 | 80.57 | 74.05 | 77.91 | 71.56 |
| ConvNeXt V2 U-Net — re-trained, global | 3 | 82.56 ± 1.31 | 76.52 ± 0.96 | 72.94 ± 0.65 | 75.68 ± 0.76 |
| SegFormer-B2 — re-trained, global | 1 | 82.94 | 76.26 | 53.07 | 76.00 |
| CrackHRSA-Net v2 (ours, final) — re-trained, per-image | 3 | 83.90 ± 0.39 | 77.03 ± 0.45 | 83.70 ± 0.15 | 79.25 ± 0.07 |
| CrackHRSA-Net v1 (ours, before the v2 screening) — re-trained, per-image | 1/3 | 83.99 ± 0.36 | 77.68 ± 0.24 | 83.31 | 78.15 |
| DCMA-Net (re-implemented) — re-trained, per-image | 3 | 82.36 ± 0.40 | 77.17 ± 0.20 | 83.54 ± 0.32 | 78.44 ± 0.15 |
| DeepCrack (Liu et al.; re-impl.) — re-trained, per-image | 1 | 79.88 | 74.91 | 78.20 | 72.58 |
| ConvNeXt V2 U-Net — re-trained, per-image | 3 | 83.10 ± 0.61 | 77.66 ± 0.93 | 72.98 ± 0.66 | 76.41 ± 0.58 |
| SegFormer-B2 — re-trained, per-image | 1 | 83.04 | 77.28 | 52.83 | 74.23 |

† Reported by Yan et al. (2025); protocol not stated. Re-trained rows: C1 checkpoint, T_R1 threshold frozen on validation; mean ± SD over n = 1/3 seeds (101, 202, 303).
