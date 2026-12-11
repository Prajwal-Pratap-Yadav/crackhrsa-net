**Computational cost on CrackMix (544 × 384)**

| Method | Parameters (M) | Model size (MB) | FLOPs (G) | Training/epoch (s) | Inference (s) |
|---|---|---|---|---|---|
| — Reported in DCMA-Net's paper (Table 6; CrackMix; 2 × RTX 4090)† |  |  |  |  |  |
| UNet (Ronneberger et al., 2015) | 31.04 | 118.51 | 174.50 | 121.07 | 46.75 |
| SegNet (Badrinarayanan et al., 2017) | 29.44 | 112.43 | 128.16 | 111.27 | 43.18 |
| PSPNet (Zhao et al., 2017) | 46.59 | 178.06 | 141.55 | 99.25 | 42.78 |
| DeepLabV3 (Chen et al., 2018) | 21.55 | 82.32 | 145.75 | 97.98 | 44.74 |
| ResUNet++ (Jha et al., 2019) | 14.48 | 55.38 | 226.31 | 203.01 | 65.77 |
| AttenUNet (Oktay et al., 2018) | 34.87 | 133.19 | 212.42 | 169.86 | 62.19 |
| UNet++ (Zhou et al., 2018) | 36.62 | 139.85 | 442.01 | 362.96 | 95.32 |
| DeepCrack1 (Liu et al., 2019) | 14.72 | 56.22 | 64.20 | 67.43 | 36.81 |
| DeepCrack2 (Zou et al., 2018) | 16.52 | 63.11 | 145.48 | 285.78 | 57.84 |
| CrackSegNet (Ran et al., 2021) | 12.15 | 46.45 | 163.33 | 559.71 | 51.32 |
| RUCNet (Yu et al., 2022) | 15.19 | 58.02 | 93.91 | 111.64 | 57.92 |
| STRNet (Kang and Cha, 2022) | 2.08 | 8.10 | 11.48 | 94.19 | 52.53 |
| ADCNet (Yan et al., 2022) | 29.36 | 112.31 | 56.58 | 103.25 | 66.35 |
| TransMUNet (Tao et al., 2023) | 22.88 | 87.54 | 128.99 | 316.52 | 93.16 |
| CrackformerII (Liu et al., 2023) | 4.55 | 19.23 | 65.23 | 396.93 | 102.85 |
| DCMA-Net (Yan et al., 2025) | 9.23 | 35.70 | 66.10 | 161.25 | 76.32 |
| — Measured here (one T4, fp16; FLOPs counted with PyTorch FlopCounterMode, given as GMACs) |  |  |  |  |  |
| CrackHRSA-Net v2 (ours, final) | 37.83 | 144.32 | 64.49 | 280.63 | 60.39 |
| CrackHRSA-Net v1 (ours, before the v2 screening) | 37.64 | 143.57 | 45.95 | 201.90 | 38.33 |
| DCMA-Net (re-implemented) | 9.36 | 35.70 | 77.43 | 234.02 | 45.40 |
| DeepCrack (Liu et al.; re-impl.) | 14.72 | 56.15 | 63.92 | 66.60 | 11.75 |
| U-Net (Ronneberger et al.) | 31.04 | 118.40 | 153.53 | – | 31.40 |
| ConvNeXt V2 U-Net | 32.58 | 124.27 | 30.22 | 105.27 | 22.13 |
| SegFormer-B2 | 27.35 | 104.32 | 47.55 | 78.35 | 19.49 |
| DeepLabV3+ (ResNet-50) | 40.35 | 153.91 | 55.10 | – | 12.04 |

† Reported by Yan et al. (2025) on 2 × RTX 4090; their FLOP unit is not stated (DeepCrack, rebuilt from its public code, gives reported/GMACs = 1.004, so the column is read as GMACs). Model size = fp32 parameters in MiB (2^20 bytes), the convention that reproduces 13 of the 16 sizes reported by Yan et al. Measured rows: one NVIDIA T4, fp16 autocast; training time per epoch = median training-only seconds per epoch of the re-trained CrackMix runs (1738 training crops after the validation hold-out, effective batch 24); inference = batch-4 latency x 1168 test crops. Hardware differs: compare within groups.
