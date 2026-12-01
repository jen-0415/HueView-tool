# SOP4 — Hypothesis testing (Appendix 4)

- generated 2026-11-30T22:29:09 from `classification_results_record.csv` (4488 test images)
- B = 10000 stratified bootstrap resamples, seed 42
- HueView = final SCC, majority vote of the six configurations with mean-softmax tie-break (hv_final)

Models evaluated:

- `baseline_effnet_final1.h5  sha256 168d5a802653  (2026-10-15T00:07:12)`
- `hueview_forehead_real.h5  sha256 d9e4d0b89e77  (2026-10-31T22:35:02)`
- `hueview_left_cheek_real.h5  sha256 14e938a53ff5  (2026-10-27T11:20:21)`
- `hueview_right_cheek_real.h5  sha256 817385194d8c  (2026-10-31T04:16:21)`
- `hueview_nose_bridge_real.h5  sha256 3e9b12c6617f  (2026-10-08T13:08:08)`
- `hueview_jawline_real.h5  sha256 37b98b8cc425  (2026-11-25T20:59:13)`
- `hueview_full_face_real.h5  sha256 9aa2afd35ab3  (2026-11-03T06:15:03)`
- `lab_scaler_forehead_real.pkl  sha256 af20b3512cfc  (2026-10-31T16:23:23)`
- `lab_scaler_left_cheek_real.pkl  sha256 4c419f68105f  (2026-10-26T22:29:44)`
- `lab_scaler_right_cheek_real.pkl  sha256 d0e655ef0d7d  (2026-10-30T20:50:52)`
- `lab_scaler_nose_bridge_real.pkl  sha256 673b94f1ad64  (2026-10-08T13:08:07)`
- `lab_scaler_jawline_real.pkl  sha256 39041bb195aa  (2026-11-25T13:47:45)`
- `lab_scaler_full_face_real.pkl  sha256 188b4c8efdaf  (2026-11-02T20:48:25)`

## Table 31.A — H01: Baseline vs. HueView, by illumination

| Stratum | Metric | Baseline | HueView | Delta | Statistic | p-value / BCa CI | Decision | Favours |
|---|---|---|---|---|---|---|---|---|
| Low | Accuracy | 0.5923 | 0.6378 | 0.0455 | b = 299, c = 395 | p = 0.0002654 | Reject | HueView |
| Low | Macro Precision | 0.4644 | 0.5703 | 0.1060 | mean diff = +0.1063 | 99.58% CI: [+0.0736, +0.1380] | Reject | HueView |
| Low | Macro Recall | 0.5005 | 0.5880 | 0.0874 | mean diff = +0.0876 | 99.58% CI: [+0.0496, +0.1241] | Reject | HueView |
| Low | Macro F1-Score | 0.4729 | 0.5654 | 0.0925 | mean diff = +0.0927 | 99.58% CI: [+0.0595, +0.1259] | Reject | HueView |
| Medium | Accuracy | 0.5339 | 0.5259 | -0.0080 | b = 346, c = 328 | p = 0.4885 | Fail to Reject |  |
| Medium | Macro Precision | 0.4223 | 0.5182 | 0.0959 | mean diff = +0.0960 | 99.58% CI: [+0.0561, +0.1332] | Reject | HueView |
| Medium | Macro Recall | 0.4362 | 0.5249 | 0.0887 | mean diff = +0.0887 | 99.58% CI: [+0.0503, +0.1273] | Reject | HueView |
| Medium | Macro F1-Score | 0.3810 | 0.4663 | 0.0853 | mean diff = +0.0852 | 99.58% CI: [+0.0503, +0.1198] | Reject | HueView |
| High | Accuracy | 0.5224 | 0.2761 | -0.2463 | b = 43, c = 10 | p = 3.386e-06 | Reject | Baseline |
| High | Macro Precision | 0.2376 | 0.2205 | -0.0171 | mean diff = -0.0174 | 99.58% CI: [-0.0853, +0.0419] | Fail to Reject |  |
| High | Macro Recall | 0.4033 | 0.3190 | -0.0843 | mean diff = -0.0843 | 99.58% CI: [-0.1495, -0.0211] | Reject | Baseline |
| High | Macro F1-Score | 0.2937 | 0.2156 | -0.0781 | mean diff = -0.0785 | 99.58% CI: [-0.1286, -0.0239] | Reject | Baseline |

## Table 31.D — H03: Baseline vs. HueView, full test set

| Stratum | Metric | Baseline | HueView | Delta | Statistic | p-value / BCa CI | Decision | Favours |
|---|---|---|---|---|---|---|---|---|
| Full test set | Accuracy | 0.5611 | 0.5711 | 0.0100 | b = 688, c = 733 | p = 0.2327 | Fail to Reject |  |
| Full test set | Macro Precision | 0.4450 | 0.5318 | 0.0868 | mean diff = +0.0868 | 98.75% CI: [+0.0664, +0.1063] | Reject | HueView |
| Full test set | Macro Recall | 0.4702 | 0.5514 | 0.0812 | mean diff = +0.0811 | 98.75% CI: [+0.0588, +0.1034] | Reject | HueView |
| Full test set | Macro F1-Score | 0.4395 | 0.5243 | 0.0848 | mean diff = +0.0848 | 98.75% CI: [+0.0647, +0.1049] | Reject | HueView |

## Table 31.B — H02 omnibus

| metric | test | statistic | p_value | Decision |
|---|---|---|---|---|
| Accuracy (omnibus) | Cochran's Q | Q = 473.484 | 0.0000 | Reject |
| Macro Precision (omnibus) | Bootstrap range across 15 pairs | significant pairs = 5 | — | Reject |
| Macro Recall (omnibus) | Bootstrap range across 15 pairs | significant pairs = 6 | — | Reject |
| Macro F1-Score (omnibus) | Bootstrap range across 15 pairs | significant pairs = 8 | — | Reject |

## Table 31.C — H02 pairwise (Delta = Region A − Region B)

| Pair | Metric | Delta | statistic | p-value / BCa CI | Decision | Favours |
|---|---|---|---|---|---|---|
| Forehead vs. Left Cheek | Accuracy | 0.0227 | b = 695, c = 797 | p = 0.008274 | Fail to Reject |  |
| Forehead vs. Left Cheek | Macro Precision | 0.0185 | mean diff = +0.0185 | 99.67% CI: [-0.0051, +0.0430] | Fail to Reject |  |
| Forehead vs. Left Cheek | Macro Recall | 0.0294 | mean diff = +0.0294 | 99.67% CI: [+0.0020, +0.0587] | Reject | Left Cheek |
| Forehead vs. Left Cheek | Macro F1-Score | 0.0267 | mean diff = +0.0267 | 99.67% CI: [+0.0022, +0.0521] | Reject | Left Cheek |
| Forehead vs. Right Cheek | Accuracy | 0.0118 | b = 739, c = 792 | p = 0.1757 | Fail to Reject |  |
| Forehead vs. Right Cheek | Macro Precision | 0.0008 | mean diff = +0.0007 | 99.67% CI: [-0.0238, +0.0254] | Fail to Reject |  |
| Forehead vs. Right Cheek | Macro Recall | -0.0048 | mean diff = -0.0048 | 99.67% CI: [-0.0362, +0.0254] | Fail to Reject |  |
| Forehead vs. Right Cheek | Macro F1-Score | 0.0027 | mean diff = +0.0027 | 99.67% CI: [-0.0229, +0.0287] | Fail to Reject |  |
| Forehead vs. Jawline | Accuracy | 0.0265 | b = 702, c = 821 | p = 0.002291 | Reject | Jawline |
| Forehead vs. Jawline | Macro Precision | 0.0066 | mean diff = +0.0065 | 99.67% CI: [-0.0195, +0.0317] | Fail to Reject |  |
| Forehead vs. Jawline | Macro Recall | 0.0040 | mean diff = +0.0038 | 99.67% CI: [-0.0300, +0.0357] | Fail to Reject |  |
| Forehead vs. Jawline | Macro F1-Score | 0.0104 | mean diff = +0.0102 | 99.67% CI: [-0.0171, +0.0369] | Fail to Reject |  |
| Forehead vs. Nose Bridge | Accuracy | -0.0094 | b = 732, c = 690 | p = 0.2655 | Fail to Reject |  |
| Forehead vs. Nose Bridge | Macro Precision | -0.0012 | mean diff = -0.0012 | 99.67% CI: [-0.0269, +0.0241] | Fail to Reject |  |
| Forehead vs. Nose Bridge | Macro Recall | 0.0077 | mean diff = +0.0078 | 99.67% CI: [-0.0220, +0.0371] | Fail to Reject |  |
| Forehead vs. Nose Bridge | Macro F1-Score | -0.0077 | mean diff = -0.0076 | 99.67% CI: [-0.0340, +0.0187] | Fail to Reject |  |
| Forehead vs. Full Face | Accuracy | 0.1529 | b = 481, c = 1167 | p = 6.007e-66 | Reject | Full Face |
| Forehead vs. Full Face | Macro Precision | 0.0811 | mean diff = +0.0811 | 99.67% CI: [+0.0526, +0.1117] | Reject | Full Face |
| Forehead vs. Full Face | Macro Recall | 0.0454 | mean diff = +0.0454 | 99.67% CI: [+0.0165, +0.0749] | Reject | Full Face |
| Forehead vs. Full Face | Macro F1-Score | 0.0858 | mean diff = +0.0858 | 99.67% CI: [+0.0585, +0.1145] | Reject | Full Face |
| Left Cheek vs. Right Cheek | Accuracy | -0.0109 | b = 672, c = 623 | p = 0.1735 | Fail to Reject |  |
| Left Cheek vs. Right Cheek | Macro Precision | -0.0177 | mean diff = -0.0177 | 99.67% CI: [-0.0397, +0.0037] | Fail to Reject |  |
| Left Cheek vs. Right Cheek | Macro Recall | -0.0342 | mean diff = -0.0341 | 99.67% CI: [-0.0629, -0.0065] | Reject | Left Cheek |
| Left Cheek vs. Right Cheek | Macro F1-Score | -0.0240 | mean diff = -0.0240 | 99.67% CI: [-0.0470, -0.0007] | Reject | Left Cheek |
| Left Cheek vs. Jawline | Accuracy | 0.0038 | b = 714, c = 731 | p = 0.6548 | Fail to Reject |  |
| Left Cheek vs. Jawline | Macro Precision | -0.0120 | mean diff = -0.0120 | 99.67% CI: [-0.0345, +0.0127] | Fail to Reject |  |
| Left Cheek vs. Jawline | Macro Recall | -0.0254 | mean diff = -0.0254 | 99.67% CI: [-0.0555, +0.0047] | Fail to Reject |  |
| Left Cheek vs. Jawline | Macro F1-Score | -0.0164 | mean diff = -0.0164 | 99.67% CI: [-0.0414, +0.0087] | Fail to Reject |  |
| Left Cheek vs. Nose Bridge | Accuracy | -0.0321 | b = 781, c = 637 | p = 0.0001304 | Reject | Left Cheek |
| Left Cheek vs. Nose Bridge | Macro Precision | -0.0197 | mean diff = -0.0198 | 99.67% CI: [-0.0445, +0.0033] | Fail to Reject |  |
| Left Cheek vs. Nose Bridge | Macro Recall | -0.0217 | mean diff = -0.0218 | 99.67% CI: [-0.0508, +0.0066] | Fail to Reject |  |
| Left Cheek vs. Nose Bridge | Macro F1-Score | -0.0344 | mean diff = -0.0346 | 99.67% CI: [-0.0596, -0.0103] | Reject | Left Cheek |
| Left Cheek vs. Full Face | Accuracy | 0.1301 | b = 482, c = 1066 | p = 5.19e-51 | Reject | Full Face |
| Left Cheek vs. Full Face | Macro Precision | 0.0626 | mean diff = +0.0626 | 99.67% CI: [+0.0344, +0.0906] | Reject | Full Face |
| Left Cheek vs. Full Face | Macro Recall | 0.0160 | mean diff = +0.0160 | 99.67% CI: [-0.0129, +0.0449] | Fail to Reject |  |
| Left Cheek vs. Full Face | Macro F1-Score | 0.0591 | mean diff = +0.0590 | 99.67% CI: [+0.0327, +0.0854] | Reject | Full Face |
| Right Cheek vs. Jawline | Accuracy | 0.0147 | b = 716, c = 782 | p = 0.08822 | Fail to Reject |  |
| Right Cheek vs. Jawline | Macro Precision | 0.0058 | mean diff = +0.0058 | 99.67% CI: [-0.0186, +0.0301] | Fail to Reject |  |
| Right Cheek vs. Jawline | Macro Recall | 0.0088 | mean diff = +0.0088 | 99.67% CI: [-0.0230, +0.0399] | Fail to Reject |  |
| Right Cheek vs. Jawline | Macro F1-Score | 0.0076 | mean diff = +0.0077 | 99.67% CI: [-0.0184, +0.0341] | Fail to Reject |  |
| Right Cheek vs. Nose Bridge | Accuracy | -0.0212 | b = 752, c = 657 | p = 0.01138 | Fail to Reject |  |
| Right Cheek vs. Nose Bridge | Macro Precision | -0.0020 | mean diff = -0.0019 | 99.67% CI: [-0.0250, +0.0215] | Fail to Reject |  |
| Right Cheek vs. Nose Bridge | Macro Recall | 0.0125 | mean diff = +0.0125 | 99.67% CI: [-0.0157, +0.0419] | Fail to Reject |  |
| Right Cheek vs. Nose Bridge | Macro F1-Score | -0.0105 | mean diff = -0.0104 | 99.67% CI: [-0.0341, +0.0135] | Fail to Reject |  |
| Right Cheek vs. Full Face | Accuracy | 0.1410 | b = 506, c = 1139 | p = 2.882e-56 | Reject | Full Face |
| Right Cheek vs. Full Face | Macro Precision | 0.0803 | mean diff = +0.0802 | 99.67% CI: [+0.0517, +0.1082] | Reject | Full Face |
| Right Cheek vs. Full Face | Macro Recall | 0.0502 | mean diff = +0.0500 | 99.67% CI: [+0.0204, +0.0799] | Reject | Full Face |
| Right Cheek vs. Full Face | Macro F1-Score | 0.0831 | mean diff = +0.0829 | 99.67% CI: [+0.0556, +0.1100] | Reject | Full Face |
| Jawline vs. Nose Bridge | Accuracy | -0.0359 | b = 820, c = 659 | p = 2.803e-05 | Reject | Jawline |
| Jawline vs. Nose Bridge | Macro Precision | -0.0078 | mean diff = -0.0078 | 99.67% CI: [-0.0318, +0.0176] | Fail to Reject |  |
| Jawline vs. Nose Bridge | Macro Recall | 0.0037 | mean diff = +0.0036 | 99.67% CI: [-0.0255, +0.0342] | Fail to Reject |  |
| Jawline vs. Nose Bridge | Macro F1-Score | -0.0181 | mean diff = -0.0181 | 99.67% CI: [-0.0430, +0.0082] | Fail to Reject |  |
| Jawline vs. Full Face | Accuracy | 0.1263 | b = 518, c = 1085 | p = 1.867e-46 | Reject | Full Face |
| Jawline vs. Full Face | Macro Precision | 0.0745 | mean diff = +0.0744 | 99.67% CI: [+0.0458, +0.1049] | Reject | Full Face |
| Jawline vs. Full Face | Macro Recall | 0.0414 | mean diff = +0.0412 | 99.67% CI: [+0.0115, +0.0716] | Reject | Full Face |
| Jawline vs. Full Face | Macro F1-Score | 0.0754 | mean diff = +0.0753 | 99.67% CI: [+0.0474, +0.1026] | Reject | Full Face |
| Nose Bridge vs. Full Face | Accuracy | 0.1622 | b = 540, c = 1268 | p = 1.623e-67 | Reject | Full Face |
| Nose Bridge vs. Full Face | Macro Precision | 0.0823 | mean diff = +0.0821 | 99.67% CI: [+0.0524, +0.1122] | Reject | Full Face |
| Nose Bridge vs. Full Face | Macro Recall | 0.0377 | mean diff = +0.0375 | 99.67% CI: [+0.0093, +0.0647] | Reject | Full Face |
| Nose Bridge vs. Full Face | Macro F1-Score | 0.0935 | mean diff = +0.0933 | 99.67% CI: [+0.0667, +0.1202] | Reject | Full Face |

## Table 33 — Final decisions

| hypothesis | basis | bins_rejected | conclusion |
|---|---|---|---|
| H01 — Accuracy | McNemar's mid-p (per bin) vs. Bonferroni alpha = 0.0042 | Low, High | Reject H0 |
| H01 — Macro Precision | 99.58% BCa CI (per bin) excludes / includes zero | Low, Medium | Reject H0 |
| H01 — Macro Recall | 99.58% BCa CI (per bin) excludes / includes zero | Low, Medium, High | Reject H0 |
| H01 — Macro F1-Score | 99.58% BCa CI (per bin) excludes / includes zero | Low, Medium, High | Reject H0 |
| H02 — Accuracy | Cochran's Q vs. alpha = 0.05; post-hoc McNemar's mid-p vs. alpha = 0.0033 | 8 of 15 pairs | Reject H0 |
| H02 — Macro Precision | Pairwise 99.67% BCa CIs exclude / include zero | 5 of 15 pairs | Reject H0 |
| H02 — Macro Recall | Pairwise 99.67% BCa CIs exclude / include zero | 6 of 15 pairs | Reject H0 |
| H02 — Macro F1-Score | Pairwise 99.67% BCa CIs exclude / include zero | 8 of 15 pairs | Reject H0 |
| H03 — Accuracy | McNemar's mid-p vs. Bonferroni alpha = 0.0125 | full test set | Fail to Reject H0 |
| H03 — Macro Precision | 98.75% BCa CI excludes / includes zero | full test set | Reject H0 |
| H03 — Macro Recall | 98.75% BCa CI excludes / includes zero | full test set | Reject H0 |
| H03 — Macro F1-Score | 98.75% BCa CI excludes / includes zero | full test set | Reject H0 |

Decision rule for H01/H02 (any bin / pair significant -> reject) is this script's reading of the manuscript; confirm with the adviser.
