**Comparability of the evaluation protocols**

| Item | DCMA-Net's paper | This work | Comparable? |
|---|---|---|---|
| DeepCrack: train / test crops | 300 / 237 | 300 / 237 (of which 60 train crops held out for validation) | same |
| CRACK500: train / test crops | 1088 / 725 | 1088 / 725 (of which 204 train crops held out for validation) | same |
| CrackTree: train / test crops | 810 / 206 | 810 / 206 (of which 162 train crops held out for validation) | same |
| CrackMix: train / test crops | 2198 / 1168 | 2198 / 1168 (of which 460 train crops held out for validation) | same |
| input size | 544 × 384 | 544 × 384 | same |
| validation split | not stated | 20 % of the training crops, grouped by source photograph | ours is stricter |
| binarisation threshold | not stated | T_R1 frozen on validation; DEF = 0.5 and other rules as secondary | unknown |
| metric aggregation | not stated (IoU inconsistent with global accumulation, P6) | both: global and per-image | both reported |
| runs per entry | mean ± SD, number not stated | mean ± SD over n = 1/3 seeds (101, 202, 303), per-seed values kept | – |
| post-processing / TTA | not stated | none (TTA only in clearly labelled Experiment I rows) | – |
| FLOP unit | 'FLOPs (G)', unit not stated | GMACs; DeepCrack rebuilt: reported/GMACs = 1.004 | calibrated |
| model size unit | 'MB', not defined | fp32 parameters in MiB (reproduces 13 of its 16 sizes) | calibrated |
| hardware | 2 × RTX 4090 | 1 × T4 per run | different |
