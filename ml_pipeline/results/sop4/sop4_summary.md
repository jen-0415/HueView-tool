# SOP4 — Hypothesis testing (Appendix 4)

- generated 2026-12-01T19:56:25 from `classification_results_record.csv` (4488 test images)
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

## Table 31.B — H02 omnibus

| metric | test | statistic | p_value | Decision |
|---|---|---|---|---|
| Accuracy (omnibus) | Cochran's Q | Q = 473.484 | 0.0000 | Reject |
| Macro Precision (omnibus) | Bootstrap range across 15 pairs | significant pairs = 5 | — | Reject |
| Macro Recall (omnibus) | Bootstrap range across 15 pairs | significant pairs = 6 | — | Reject |
| Macro F1-Score (omnibus) | Bootstrap range across 15 pairs | significant pairs = 8 | — | Reject |

## Table 31.C — H02 pairwise (Delta = Region B − Region A)

| Pair | Metric | Delta | statistic | p-value / BCa CI | Decision | Favours |
|---|---|---|---|---|---|---|
| Forehead vs. Left Cheek | Accuracy | 0.0227 | b = 695, c = 797 | p = 0.008274 | Fail to Reject |  |
| Forehead vs. Left Cheek | Macro Precision | 0.0185 | mean diff = +0.0184 | 99.67% CI: [-0.0059, +0.0422] | Fail to Reject |  |
| Forehead vs. Left Cheek | Macro Recall | 0.0294 | mean diff = +0.0293 | 99.67% CI: [+0.0007, +0.0585] | Reject | Left Cheek |
| Forehead vs. Left Cheek | Macro F1-Score | 0.0267 | mean diff = +0.0266 | 99.67% CI: [+0.0015, +0.0524] | Reject | Left Cheek |
| Forehead vs. Right Cheek | Accuracy | 0.0118 | b = 739, c = 792 | p = 0.1757 | Fail to Reject |  |
| Forehead vs. Right Cheek | Macro Precision | 0.0008 | mean diff = +0.0009 | 99.67% CI: [-0.0241, +0.0255] | Fail to Reject |  |
| Forehead vs. Right Cheek | Macro Recall | -0.0048 | mean diff = -0.0046 | 99.67% CI: [-0.0349, +0.0266] | Fail to Reject |  |
| Forehead vs. Right Cheek | Macro F1-Score | 0.0027 | mean diff = +0.0029 | 99.67% CI: [-0.0230, +0.0291] | Fail to Reject |  |
| Forehead vs. Jawline | Accuracy | 0.0265 | b = 702, c = 821 | p = 0.002291 | Reject | Jawline |
| Forehead vs. Jawline | Macro Precision | 0.0066 | mean diff = +0.0065 | 99.67% CI: [-0.0180, +0.0312] | Fail to Reject |  |
| Forehead vs. Jawline | Macro Recall | 0.0040 | mean diff = +0.0040 | 99.67% CI: [-0.0267, +0.0359] | Fail to Reject |  |
| Forehead vs. Jawline | Macro F1-Score | 0.0104 | mean diff = +0.0103 | 99.67% CI: [-0.0152, +0.0370] | Fail to Reject |  |
| Forehead vs. Nose Bridge | Accuracy | -0.0094 | b = 732, c = 690 | p = 0.2655 | Fail to Reject |  |
| Forehead vs. Nose Bridge | Macro Precision | -0.0012 | mean diff = -0.0012 | 99.67% CI: [-0.0272, +0.0252] | Fail to Reject |  |
| Forehead vs. Nose Bridge | Macro Recall | 0.0077 | mean diff = +0.0076 | 99.67% CI: [-0.0227, +0.0377] | Fail to Reject |  |
| Forehead vs. Nose Bridge | Macro F1-Score | -0.0077 | mean diff = -0.0078 | 99.67% CI: [-0.0342, +0.0181] | Fail to Reject |  |
| Forehead vs. Full Face | Accuracy | 0.1529 | b = 481, c = 1167 | p = 6.007e-66 | Reject | Full Face |
| Forehead vs. Full Face | Macro Precision | 0.0811 | mean diff = +0.0811 | 99.67% CI: [+0.0523, +0.1114] | Reject | Full Face |
| Forehead vs. Full Face | Macro Recall | 0.0454 | mean diff = +0.0454 | 99.67% CI: [+0.0159, +0.0753] | Reject | Full Face |
| Forehead vs. Full Face | Macro F1-Score | 0.0858 | mean diff = +0.0857 | 99.67% CI: [+0.0588, +0.1138] | Reject | Full Face |
| Left Cheek vs. Right Cheek | Accuracy | -0.0109 | b = 672, c = 623 | p = 0.1735 | Fail to Reject |  |
| Left Cheek vs. Right Cheek | Macro Precision | -0.0177 | mean diff = -0.0178 | 99.67% CI: [-0.0396, +0.0031] | Fail to Reject |  |
| Left Cheek vs. Right Cheek | Macro Recall | -0.0342 | mean diff = -0.0343 | 99.67% CI: [-0.0619, -0.0083] | Reject | Left Cheek |
| Left Cheek vs. Right Cheek | Macro F1-Score | -0.0240 | mean diff = -0.0240 | 99.67% CI: [-0.0470, -0.0018] | Reject | Left Cheek |
| Left Cheek vs. Jawline | Accuracy | 0.0038 | b = 714, c = 731 | p = 0.6548 | Fail to Reject |  |
| Left Cheek vs. Jawline | Macro Precision | -0.0120 | mean diff = -0.0118 | 99.67% CI: [-0.0353, +0.0101] | Fail to Reject |  |
| Left Cheek vs. Jawline | Macro Recall | -0.0254 | mean diff = -0.0251 | 99.67% CI: [-0.0558, +0.0046] | Fail to Reject |  |
| Left Cheek vs. Jawline | Macro F1-Score | -0.0164 | mean diff = -0.0162 | 99.67% CI: [-0.0421, +0.0075] | Fail to Reject |  |
| Left Cheek vs. Nose Bridge | Accuracy | -0.0321 | b = 781, c = 637 | p = 0.0001304 | Reject | Left Cheek |
| Left Cheek vs. Nose Bridge | Macro Precision | -0.0197 | mean diff = -0.0199 | 99.67% CI: [-0.0433, +0.0039] | Fail to Reject |  |
| Left Cheek vs. Nose Bridge | Macro Recall | -0.0217 | mean diff = -0.0219 | 99.67% CI: [-0.0514, +0.0067] | Fail to Reject |  |
| Left Cheek vs. Nose Bridge | Macro F1-Score | -0.0344 | mean diff = -0.0346 | 99.67% CI: [-0.0593, -0.0100] | Reject | Left Cheek |
| Left Cheek vs. Full Face | Accuracy | 0.1301 | b = 482, c = 1066 | p = 5.19e-51 | Reject | Full Face |
| Left Cheek vs. Full Face | Macro Precision | 0.0626 | mean diff = +0.0625 | 99.67% CI: [+0.0349, +0.0909] | Reject | Full Face |
| Left Cheek vs. Full Face | Macro Recall | 0.0160 | mean diff = +0.0159 | 99.67% CI: [-0.0131, +0.0442] | Fail to Reject |  |
| Left Cheek vs. Full Face | Macro F1-Score | 0.0591 | mean diff = +0.0589 | 99.67% CI: [+0.0322, +0.0860] | Reject | Full Face |
| Right Cheek vs. Jawline | Accuracy | 0.0147 | b = 716, c = 782 | p = 0.08822 | Fail to Reject |  |
| Right Cheek vs. Jawline | Macro Precision | 0.0058 | mean diff = +0.0059 | 99.67% CI: [-0.0174, +0.0294] | Fail to Reject |  |
| Right Cheek vs. Jawline | Macro Recall | 0.0088 | mean diff = +0.0088 | 99.67% CI: [-0.0226, +0.0406] | Fail to Reject |  |
| Right Cheek vs. Jawline | Macro F1-Score | 0.0076 | mean diff = +0.0077 | 99.67% CI: [-0.0185, +0.0335] | Fail to Reject |  |
| Right Cheek vs. Nose Bridge | Accuracy | -0.0212 | b = 752, c = 657 | p = 0.01138 | Fail to Reject |  |
| Right Cheek vs. Nose Bridge | Macro Precision | -0.0020 | mean diff = -0.0019 | 99.67% CI: [-0.0264, +0.0213] | Fail to Reject |  |
| Right Cheek vs. Nose Bridge | Macro Recall | 0.0125 | mean diff = +0.0125 | 99.67% CI: [-0.0181, +0.0416] | Fail to Reject |  |
| Right Cheek vs. Nose Bridge | Macro F1-Score | -0.0105 | mean diff = -0.0104 | 99.67% CI: [-0.0359, +0.0141] | Fail to Reject |  |
| Right Cheek vs. Full Face | Accuracy | 0.1410 | b = 506, c = 1139 | p = 2.882e-56 | Reject | Full Face |
| Right Cheek vs. Full Face | Macro Precision | 0.0803 | mean diff = +0.0805 | 99.67% CI: [+0.0504, +0.1100] | Reject | Full Face |
| Right Cheek vs. Full Face | Macro Recall | 0.0502 | mean diff = +0.0504 | 99.67% CI: [+0.0200, +0.0804] | Reject | Full Face |
| Right Cheek vs. Full Face | Macro F1-Score | 0.0831 | mean diff = +0.0832 | 99.67% CI: [+0.0553, +0.1102] | Reject | Full Face |
| Jawline vs. Nose Bridge | Accuracy | -0.0359 | b = 820, c = 659 | p = 2.803e-05 | Reject | Jawline |
| Jawline vs. Nose Bridge | Macro Precision | -0.0078 | mean diff = -0.0077 | 99.67% CI: [-0.0335, +0.0177] | Fail to Reject |  |
| Jawline vs. Nose Bridge | Macro Recall | 0.0037 | mean diff = +0.0037 | 99.67% CI: [-0.0263, +0.0342] | Fail to Reject |  |
| Jawline vs. Nose Bridge | Macro F1-Score | -0.0181 | mean diff = -0.0181 | 99.67% CI: [-0.0442, +0.0080] | Fail to Reject |  |
| Jawline vs. Full Face | Accuracy | 0.1263 | b = 518, c = 1085 | p = 1.867e-46 | Reject | Full Face |
| Jawline vs. Full Face | Macro Precision | 0.0745 | mean diff = +0.0745 | 99.67% CI: [+0.0472, +0.1058] | Reject | Full Face |
| Jawline vs. Full Face | Macro Recall | 0.0414 | mean diff = +0.0414 | 99.67% CI: [+0.0134, +0.0729] | Reject | Full Face |
| Jawline vs. Full Face | Macro F1-Score | 0.0754 | mean diff = +0.0754 | 99.67% CI: [+0.0492, +0.1043] | Reject | Full Face |
| Nose Bridge vs. Full Face | Accuracy | 0.1622 | b = 540, c = 1268 | p = 1.623e-67 | Reject | Full Face |
| Nose Bridge vs. Full Face | Macro Precision | 0.0823 | mean diff = +0.0823 | 99.67% CI: [+0.0521, +0.1119] | Reject | Full Face |
| Nose Bridge vs. Full Face | Macro Recall | 0.0377 | mean diff = +0.0377 | 99.67% CI: [+0.0091, +0.0679] | Reject | Full Face |
| Nose Bridge vs. Full Face | Macro F1-Score | 0.0935 | mean diff = +0.0935 | 99.67% CI: [+0.0661, +0.1218] | Reject | Full Face |

## Table 31.D — H03 omnibus (Cochran's Q per illumination bin)

| illumination | n | statistic | p_value | Decision |
|---|---|---|---|---|
| Low | 2112 | Q = 116.793 | 0.0000 | Reject |
| Medium | 2242 | Q = 411.824 | 0.0000 | Reject |
| High | 134 | Q = 21.780 | 0.0006 | Reject |

## Table 31.E — H03 pairwise, per illumination bin

| stratum | Pair | Metric | Delta | statistic | p-value / BCa CI | Decision | Favours |
|---|---|---|---|---|---|---|---|
| Low | Forehead vs. Left Cheek | Accuracy | 0.0251 | b = 314, c = 367 | p = 0.04233 | Fail to Reject |  |
| Low | Forehead vs. Left Cheek | Macro Precision | 0.0261 | mean diff = +0.0262 | 99.89% CI: [-0.0135, +0.0669] | Fail to Reject |  |
| Low | Forehead vs. Left Cheek | Macro Recall | 0.0320 | mean diff = +0.0320 | 99.89% CI: [-0.0146, +0.0809] | Fail to Reject |  |
| Low | Forehead vs. Left Cheek | Macro F1-Score | 0.0274 | mean diff = +0.0275 | 99.89% CI: [-0.0128, +0.0707] | Fail to Reject |  |
| Low | Forehead vs. Right Cheek | Accuracy | -0.0336 | b = 401, c = 330 | p = 0.008639 | Fail to Reject |  |
| Low | Forehead vs. Right Cheek | Macro Precision | -0.0353 | mean diff = -0.0353 | 99.89% CI: [-0.0759, +0.0067] | Fail to Reject |  |
| Low | Forehead vs. Right Cheek | Macro Recall | -0.0712 | mean diff = -0.0711 | 99.89% CI: [-0.1203, -0.0186] | Reject | Forehead |
| Low | Forehead vs. Right Cheek | Macro F1-Score | -0.0528 | mean diff = -0.0527 | 99.89% CI: [-0.0942, -0.0076] | Reject | Forehead |
| Low | Forehead vs. Jawline | Accuracy | 0.0057 | b = 361, c = 373 | p = 0.6581 | Fail to Reject |  |
| Low | Forehead vs. Jawline | Macro Precision | -0.0106 | mean diff = -0.0105 | 99.89% CI: [-0.0517, +0.0323] | Fail to Reject |  |
| Low | Forehead vs. Jawline | Macro Recall | -0.0248 | mean diff = -0.0248 | 99.89% CI: [-0.0768, +0.0286] | Fail to Reject |  |
| Low | Forehead vs. Jawline | Macro F1-Score | -0.0151 | mean diff = -0.0151 | 99.89% CI: [-0.0591, +0.0311] | Fail to Reject |  |
| Low | Forehead vs. Nose Bridge | Accuracy | -0.0128 | b = 350, c = 323 | p = 0.2983 | Fail to Reject |  |
| Low | Forehead vs. Nose Bridge | Macro Precision | -0.0251 | mean diff = -0.0253 | 99.89% CI: [-0.0702, +0.0173] | Fail to Reject |  |
| Low | Forehead vs. Nose Bridge | Macro Recall | -0.0282 | mean diff = -0.0284 | 99.89% CI: [-0.0749, +0.0203] | Fail to Reject |  |
| Low | Forehead vs. Nose Bridge | Macro F1-Score | -0.0417 | mean diff = -0.0420 | 99.89% CI: [-0.0840, -0.0005] | Reject | Forehead |
| Low | Forehead vs. Full Face | Accuracy | 0.0881 | b = 285, c = 471 | p = 1.088e-11 | Reject | Full Face |
| Low | Forehead vs. Full Face | Macro Precision | 0.0560 | mean diff = +0.0560 | 99.89% CI: [+0.0073, +0.1025] | Reject | Full Face |
| Low | Forehead vs. Full Face | Macro Recall | 0.0020 | mean diff = +0.0019 | 99.89% CI: [-0.0502, +0.0505] | Fail to Reject |  |
| Low | Forehead vs. Full Face | Macro F1-Score | 0.0440 | mean diff = +0.0438 | 99.89% CI: [-0.0062, +0.0898] | Fail to Reject |  |
| Low | Left Cheek vs. Right Cheek | Accuracy | -0.0587 | b = 334, c = 210 | p = 9.602e-08 | Reject | Left Cheek |
| Low | Left Cheek vs. Right Cheek | Macro Precision | -0.0614 | mean diff = -0.0616 | 99.89% CI: [-0.0969, -0.0271] | Reject | Left Cheek |
| Low | Left Cheek vs. Right Cheek | Macro Recall | -0.1032 | mean diff = -0.1034 | 99.89% CI: [-0.1443, -0.0607] | Reject | Left Cheek |
| Low | Left Cheek vs. Right Cheek | Macro F1-Score | -0.0801 | mean diff = -0.0803 | 99.89% CI: [-0.1168, -0.0432] | Reject | Left Cheek |
| Low | Left Cheek vs. Jawline | Accuracy | -0.0194 | b = 347, c = 306 | p = 0.1088 | Fail to Reject |  |
| Low | Left Cheek vs. Jawline | Macro Precision | -0.0366 | mean diff = -0.0365 | 99.89% CI: [-0.0757, +0.0009] | Fail to Reject |  |
| Low | Left Cheek vs. Jawline | Macro Recall | -0.0568 | mean diff = -0.0565 | 99.89% CI: [-0.1035, -0.0105] | Reject | Left Cheek |
| Low | Left Cheek vs. Jawline | Macro F1-Score | -0.0425 | mean diff = -0.0423 | 99.89% CI: [-0.0852, -0.0031] | Reject | Left Cheek |
| Low | Left Cheek vs. Nose Bridge | Accuracy | -0.0379 | b = 367, c = 287 | p = 0.001752 | Fail to Reject |  |
| Low | Left Cheek vs. Nose Bridge | Macro Precision | -0.0511 | mean diff = -0.0512 | 99.89% CI: [-0.0913, -0.0109] | Reject | Left Cheek |
| Low | Left Cheek vs. Nose Bridge | Macro Recall | -0.0601 | mean diff = -0.0602 | 99.89% CI: [-0.1067, -0.0151] | Reject | Left Cheek |
| Low | Left Cheek vs. Nose Bridge | Macro F1-Score | -0.0691 | mean diff = -0.0691 | 99.89% CI: [-0.1115, -0.0302] | Reject | Left Cheek |
| Low | Left Cheek vs. Full Face | Accuracy | 0.0630 | b = 246, c = 379 | p = 9.536e-08 | Reject | Full Face |
| Low | Left Cheek vs. Full Face | Macro Precision | 0.0299 | mean diff = +0.0299 | 99.89% CI: [-0.0130, +0.0767] | Fail to Reject |  |
| Low | Left Cheek vs. Full Face | Macro Recall | -0.0300 | mean diff = -0.0300 | 99.89% CI: [-0.0752, +0.0195] | Fail to Reject |  |
| Low | Left Cheek vs. Full Face | Macro F1-Score | 0.0166 | mean diff = +0.0164 | 99.89% CI: [-0.0264, +0.0614] | Fail to Reject |  |
| Low | Right Cheek vs. Jawline | Accuracy | 0.0393 | b = 272, c = 355 | p = 0.0009116 | Reject | Jawline |
| Low | Right Cheek vs. Jawline | Macro Precision | 0.0248 | mean diff = +0.0246 | 99.89% CI: [-0.0159, +0.0642] | Fail to Reject |  |
| Low | Right Cheek vs. Jawline | Macro Recall | 0.0464 | mean diff = +0.0462 | 99.89% CI: [+0.0017, +0.0935] | Reject | Jawline |
| Low | Right Cheek vs. Jawline | Macro F1-Score | 0.0376 | mean diff = +0.0375 | 99.89% CI: [-0.0043, +0.0779] | Fail to Reject |  |
| Low | Right Cheek vs. Nose Bridge | Accuracy | 0.0208 | b = 293, c = 337 | p = 0.07976 | Fail to Reject |  |
| Low | Right Cheek vs. Nose Bridge | Macro Precision | 0.0103 | mean diff = +0.0102 | 99.89% CI: [-0.0336, +0.0539] | Fail to Reject |  |
| Low | Right Cheek vs. Nose Bridge | Macro Recall | 0.0430 | mean diff = +0.0431 | 99.89% CI: [-0.0018, +0.0870] | Fail to Reject |  |
| Low | Right Cheek vs. Nose Bridge | Macro F1-Score | 0.0110 | mean diff = +0.0110 | 99.89% CI: [-0.0302, +0.0523] | Fail to Reject |  |
| Low | Right Cheek vs. Full Face | Accuracy | 0.1217 | b = 227, c = 484 | p = 2.033e-22 | Reject | Full Face |
| Low | Right Cheek vs. Full Face | Macro Precision | 0.0913 | mean diff = +0.0914 | 99.89% CI: [+0.0446, +0.1382] | Reject | Full Face |
| Low | Right Cheek vs. Full Face | Macro Recall | 0.0732 | mean diff = +0.0732 | 99.89% CI: [+0.0247, +0.1237] | Reject | Full Face |
| Low | Right Cheek vs. Full Face | Macro F1-Score | 0.0967 | mean diff = +0.0967 | 99.89% CI: [+0.0529, +0.1429] | Reject | Full Face |
| Low | Jawline vs. Nose Bridge | Accuracy | -0.0185 | b = 357, c = 318 | p = 0.1336 | Fail to Reject |  |
| Low | Jawline vs. Nose Bridge | Macro Precision | -0.0145 | mean diff = -0.0144 | 99.89% CI: [-0.0584, +0.0287] | Fail to Reject |  |
| Low | Jawline vs. Nose Bridge | Macro Recall | -0.0033 | mean diff = -0.0032 | 99.89% CI: [-0.0488, +0.0409] | Fail to Reject |  |
| Low | Jawline vs. Nose Bridge | Macro F1-Score | -0.0266 | mean diff = -0.0265 | 99.89% CI: [-0.0689, +0.0161] | Fail to Reject |  |
| Low | Jawline vs. Full Face | Accuracy | 0.0824 | b = 240, c = 414 | p = 7.981e-12 | Reject | Full Face |
| Low | Jawline vs. Full Face | Macro Precision | 0.0665 | mean diff = +0.0665 | 99.89% CI: [+0.0224, +0.1161] | Reject | Full Face |
| Low | Jawline vs. Full Face | Macro Recall | 0.0268 | mean diff = +0.0267 | 99.89% CI: [-0.0208, +0.0752] | Fail to Reject |  |
| Low | Jawline vs. Full Face | Macro F1-Score | 0.0591 | mean diff = +0.0589 | 99.89% CI: [+0.0148, +0.1049] | Reject | Full Face |
| Low | Nose Bridge vs. Full Face | Accuracy | 0.1009 | b = 282, c = 495 | p = 1.535e-14 | Reject | Full Face |
| Low | Nose Bridge vs. Full Face | Macro Precision | 0.0810 | mean diff = +0.0812 | 99.89% CI: [+0.0340, +0.1301] | Reject | Full Face |
| Low | Nose Bridge vs. Full Face | Macro Recall | 0.0302 | mean diff = +0.0302 | 99.89% CI: [-0.0160, +0.0782] | Fail to Reject |  |
| Low | Nose Bridge vs. Full Face | Macro F1-Score | 0.0857 | mean diff = +0.0857 | 99.89% CI: [+0.0420, +0.1332] | Reject | Full Face |
| Medium | Forehead vs. Left Cheek | Accuracy | 0.0205 | b = 372, c = 418 | p = 0.1019 | Fail to Reject |  |
| Medium | Forehead vs. Left Cheek | Macro Precision | 0.0194 | mean diff = +0.0194 | 99.89% CI: [-0.0222, +0.0590] | Fail to Reject |  |
| Medium | Forehead vs. Left Cheek | Macro Recall | 0.0384 | mean diff = +0.0386 | 99.89% CI: [-0.0118, +0.0860] | Fail to Reject |  |
| Medium | Forehead vs. Left Cheek | Macro F1-Score | 0.0335 | mean diff = +0.0336 | 99.89% CI: [-0.0074, +0.0746] | Fail to Reject |  |
| Medium | Forehead vs. Right Cheek | Accuracy | 0.0508 | b = 326, c = 440 | p = 3.732e-05 | Reject | Right Cheek |
| Medium | Forehead vs. Right Cheek | Macro Precision | 0.0408 | mean diff = +0.0408 | 99.89% CI: [+0.0014, +0.0839] | Reject | Right Cheek |
| Medium | Forehead vs. Right Cheek | Macro Recall | 0.0617 | mean diff = +0.0617 | 99.89% CI: [+0.0109, +0.1106] | Reject | Right Cheek |
| Medium | Forehead vs. Right Cheek | Macro F1-Score | 0.0507 | mean diff = +0.0508 | 99.89% CI: [+0.0116, +0.0910] | Reject | Right Cheek |
| Medium | Forehead vs. Jawline | Accuracy | 0.0446 | b = 326, c = 426 | p = 0.0002631 | Reject | Jawline |
| Medium | Forehead vs. Jawline | Macro Precision | 0.0414 | mean diff = +0.0413 | 99.89% CI: [+0.0000, +0.0812] | Reject | Jawline |
| Medium | Forehead vs. Jawline | Macro Recall | 0.0481 | mean diff = +0.0480 | 99.89% CI: [-0.0050, +0.1027] | Fail to Reject |  |
| Medium | Forehead vs. Jawline | Macro F1-Score | 0.0407 | mean diff = +0.0406 | 99.89% CI: [-0.0012, +0.0827] | Fail to Reject |  |
| Medium | Forehead vs. Nose Bridge | Accuracy | -0.0094 | b = 375, c = 354 | p = 0.437 | Fail to Reject |  |
| Medium | Forehead vs. Nose Bridge | Macro Precision | 0.0166 | mean diff = +0.0166 | 99.89% CI: [-0.0265, +0.0575] | Fail to Reject |  |
| Medium | Forehead vs. Nose Bridge | Macro Recall | 0.0506 | mean diff = +0.0504 | 99.89% CI: [-0.0016, +0.1026] | Fail to Reject |  |
| Medium | Forehead vs. Nose Bridge | Macro F1-Score | 0.0223 | mean diff = +0.0224 | 99.89% CI: [-0.0241, +0.0613] | Fail to Reject |  |
| Medium | Forehead vs. Full Face | Accuracy | 0.2119 | b = 187, c = 662 | p = 3.942e-63 | Reject | Full Face |
| Medium | Forehead vs. Full Face | Macro Precision | 0.1097 | mean diff = +0.1096 | 99.89% CI: [+0.0630, +0.1621] | Reject | Full Face |
| Medium | Forehead vs. Full Face | Macro Recall | 0.0874 | mean diff = +0.0873 | 99.89% CI: [+0.0367, +0.1347] | Reject | Full Face |
| Medium | Forehead vs. Full Face | Macro F1-Score | 0.1296 | mean diff = +0.1294 | 99.89% CI: [+0.0861, +0.1714] | Reject | Full Face |
| Medium | Left Cheek vs. Right Cheek | Accuracy | 0.0303 | b = 327, c = 395 | p = 0.01139 | Fail to Reject |  |
| Medium | Left Cheek vs. Right Cheek | Macro Precision | 0.0214 | mean diff = +0.0215 | 99.89% CI: [-0.0160, +0.0576] | Fail to Reject |  |
| Medium | Left Cheek vs. Right Cheek | Macro Recall | 0.0233 | mean diff = +0.0234 | 99.89% CI: [-0.0230, +0.0696] | Fail to Reject |  |
| Medium | Left Cheek vs. Right Cheek | Macro F1-Score | 0.0172 | mean diff = +0.0172 | 99.89% CI: [-0.0216, +0.0559] | Fail to Reject |  |
| Medium | Left Cheek vs. Jawline | Accuracy | 0.0241 | b = 352, c = 406 | p = 0.04992 | Fail to Reject |  |
| Medium | Left Cheek vs. Jawline | Macro Precision | 0.0220 | mean diff = +0.0220 | 99.89% CI: [-0.0156, +0.0574] | Fail to Reject |  |
| Medium | Left Cheek vs. Jawline | Macro Recall | 0.0097 | mean diff = +0.0097 | 99.89% CI: [-0.0403, +0.0545] | Fail to Reject |  |
| Medium | Left Cheek vs. Jawline | Macro F1-Score | 0.0072 | mean diff = +0.0072 | 99.89% CI: [-0.0327, +0.0459] | Fail to Reject |  |
| Medium | Left Cheek vs. Nose Bridge | Accuracy | -0.0299 | b = 405, c = 338 | p = 0.01398 | Fail to Reject |  |
| Medium | Left Cheek vs. Nose Bridge | Macro Precision | -0.0028 | mean diff = -0.0027 | 99.89% CI: [-0.0395, +0.0357] | Fail to Reject |  |
| Medium | Left Cheek vs. Nose Bridge | Macro Recall | 0.0122 | mean diff = +0.0123 | 99.89% CI: [-0.0360, +0.0607] | Fail to Reject |  |
| Medium | Left Cheek vs. Nose Bridge | Macro F1-Score | -0.0111 | mean diff = -0.0110 | 99.89% CI: [-0.0508, +0.0291] | Fail to Reject |  |
| Medium | Left Cheek vs. Full Face | Accuracy | 0.1913 | b = 224, c = 653 | p = 1.63e-49 | Reject | Full Face |
| Medium | Left Cheek vs. Full Face | Macro Precision | 0.0903 | mean diff = +0.0904 | 99.89% CI: [+0.0447, +0.1402] | Reject | Full Face |
| Medium | Left Cheek vs. Full Face | Macro Recall | 0.0490 | mean diff = +0.0489 | 99.89% CI: [-0.0020, +0.0982] | Fail to Reject |  |
| Medium | Left Cheek vs. Full Face | Macro F1-Score | 0.0961 | mean diff = +0.0959 | 99.89% CI: [+0.0530, +0.1384] | Reject | Full Face |
| Medium | Right Cheek vs. Jawline | Accuracy | -0.0062 | b = 420, c = 406 | p = 0.6264 | Fail to Reject |  |
| Medium | Right Cheek vs. Jawline | Macro Precision | 0.0006 | mean diff = +0.0006 | 99.89% CI: [-0.0407, +0.0391] | Fail to Reject |  |
| Medium | Right Cheek vs. Jawline | Macro Recall | -0.0136 | mean diff = -0.0135 | 99.89% CI: [-0.0735, +0.0436] | Fail to Reject |  |
| Medium | Right Cheek vs. Jawline | Macro F1-Score | -0.0099 | mean diff = -0.0100 | 99.89% CI: [-0.0550, +0.0340] | Fail to Reject |  |
| Medium | Right Cheek vs. Nose Bridge | Accuracy | -0.0602 | b = 443, c = 308 | p = 7.984e-07 | Reject | Right Cheek |
| Medium | Right Cheek vs. Nose Bridge | Macro Precision | -0.0242 | mean diff = -0.0241 | 99.89% CI: [-0.0614, +0.0115] | Fail to Reject |  |
| Medium | Right Cheek vs. Nose Bridge | Macro Recall | -0.0111 | mean diff = -0.0111 | 99.89% CI: [-0.0626, +0.0357] | Fail to Reject |  |
| Medium | Right Cheek vs. Nose Bridge | Macro F1-Score | -0.0283 | mean diff = -0.0282 | 99.89% CI: [-0.0666, +0.0086] | Fail to Reject |  |
| Medium | Right Cheek vs. Full Face | Accuracy | 0.1610 | b = 269, c = 630 | p = 2.971e-34 | Reject | Full Face |
| Medium | Right Cheek vs. Full Face | Macro Precision | 0.0689 | mean diff = +0.0690 | 99.89% CI: [+0.0221, +0.1214] | Reject | Full Face |
| Medium | Right Cheek vs. Full Face | Macro Recall | 0.0257 | mean diff = +0.0258 | 99.89% CI: [-0.0260, +0.0766] | Fail to Reject |  |
| Medium | Right Cheek vs. Full Face | Macro F1-Score | 0.0789 | mean diff = +0.0789 | 99.89% CI: [+0.0340, +0.1244] | Reject | Full Face |
| Medium | Jawline vs. Nose Bridge | Accuracy | -0.0540 | b = 443, c = 322 | p = 1.184e-05 | Reject | Jawline |
| Medium | Jawline vs. Nose Bridge | Macro Precision | -0.0248 | mean diff = -0.0245 | 99.89% CI: [-0.0609, +0.0116] | Fail to Reject |  |
| Medium | Jawline vs. Nose Bridge | Macro Recall | 0.0025 | mean diff = +0.0028 | 99.89% CI: [-0.0454, +0.0509] | Fail to Reject |  |
| Medium | Jawline vs. Nose Bridge | Macro F1-Score | -0.0184 | mean diff = -0.0181 | 99.89% CI: [-0.0555, +0.0183] | Fail to Reject |  |
| Medium | Jawline vs. Full Face | Accuracy | 0.1673 | b = 260, c = 635 | p = 4.454e-37 | Reject | Full Face |
| Medium | Jawline vs. Full Face | Macro Precision | 0.0683 | mean diff = +0.0684 | 99.89% CI: [+0.0212, +0.1184] | Reject | Full Face |
| Medium | Jawline vs. Full Face | Macro Recall | 0.0393 | mean diff = +0.0393 | 99.89% CI: [-0.0113, +0.0870] | Fail to Reject |  |
| Medium | Jawline vs. Full Face | Macro F1-Score | 0.0889 | mean diff = +0.0887 | 99.89% CI: [+0.0435, +0.1326] | Reject | Full Face |
| Medium | Nose Bridge vs. Full Face | Accuracy | 0.2212 | b = 245, c = 741 | p = 1.075e-58 | Reject | Full Face |
| Medium | Nose Bridge vs. Full Face | Macro Precision | 0.0931 | mean diff = +0.0935 | 99.89% CI: [+0.0433, +0.1469] | Reject | Full Face |
| Medium | Nose Bridge vs. Full Face | Macro Recall | 0.0368 | mean diff = +0.0372 | 99.89% CI: [-0.0136, +0.0917] | Fail to Reject |  |
| Medium | Nose Bridge vs. Full Face | Macro F1-Score | 0.1072 | mean diff = +0.1075 | 99.89% CI: [+0.0609, +0.1526] | Reject | Full Face |
| High | Forehead vs. Left Cheek | Accuracy | 0.0224 | b = 9, c = 12 | p = 0.5235 | Fail to Reject |  |
| High | Forehead vs. Left Cheek | Macro Precision | 0.1041 | mean diff = +0.1080 | 99.89% CI: [-0.0346, +0.2401] | Fail to Reject |  |
| High | Forehead vs. Left Cheek | Macro Recall | 0.0040 | mean diff = +0.0043 | 99.89% CI: [-0.0599, +0.0681] | Fail to Reject |  |
| High | Forehead vs. Left Cheek | Macro F1-Score | 0.0714 | mean diff = +0.0720 | 99.89% CI: [-0.0108, +0.1692] | Fail to Reject |  |
| High | Forehead vs. Right Cheek | Accuracy | 0.0746 | b = 12, c = 22 | p = 0.08953 | Fail to Reject |  |
| High | Forehead vs. Right Cheek | Macro Precision | 0.1670 | mean diff = +0.1656 | 99.89% CI: [+0.0100, +0.3300] | Reject | Right Cheek |
| High | Forehead vs. Right Cheek | Macro Recall | 0.0304 | mean diff = +0.0303 | 99.89% CI: [-0.0455, +0.1255] | Fail to Reject |  |
| High | Forehead vs. Right Cheek | Macro F1-Score | 0.1011 | mean diff = +0.0982 | 99.89% CI: [+0.0175, +0.1929] | Reject | Right Cheek |
| High | Forehead vs. Jawline | Accuracy | 0.0522 | b = 15, c = 22 | p = 0.2559 | Fail to Reject |  |
| High | Forehead vs. Jawline | Macro Precision | 0.1135 | mean diff = +0.1210 | 99.89% CI: [-0.0691, +0.2486] | Fail to Reject |  |
| High | Forehead vs. Jawline | Macro Recall | 0.0295 | mean diff = +0.0296 | 99.89% CI: [-0.0540, +0.1282] | Fail to Reject |  |
| High | Forehead vs. Jawline | Macro F1-Score | 0.1124 | mean diff = +0.1146 | 99.89% CI: [-0.0022, +0.2256] | Fail to Reject |  |
| High | Forehead vs. Nose Bridge | Accuracy | 0.0448 | b = 7, c = 13 | p = 0.1892 | Fail to Reject |  |
| High | Forehead vs. Nose Bridge | Macro Precision | 0.0594 | mean diff = +0.0590 | 99.89% CI: [-0.0700, +0.1693] | Fail to Reject |  |
| High | Forehead vs. Nose Bridge | Macro Recall | 0.0471 | mean diff = +0.0472 | 99.89% CI: [-0.0236, +0.1329] | Fail to Reject |  |
| High | Forehead vs. Nose Bridge | Macro F1-Score | 0.0605 | mean diff = +0.0597 | 99.89% CI: [-0.0140, +0.1266] | Fail to Reject |  |
| High | Forehead vs. Full Face | Accuracy | 0.1866 | b = 9, c = 34 | p = 0.000106 | Reject | Full Face |
| High | Forehead vs. Full Face | Macro Precision | 0.0966 | mean diff = +0.0947 | 99.89% CI: [-0.0665, +0.1566] | Fail to Reject |  |
| High | Forehead vs. Full Face | Macro Recall | 0.0639 | mean diff = +0.0637 | 99.89% CI: [-0.0065, +0.1389] | Fail to Reject |  |
| High | Forehead vs. Full Face | Macro F1-Score | 0.1140 | mean diff = +0.1117 | 99.89% CI: [+0.0465, +0.1750] | Reject | Full Face |
| High | Left Cheek vs. Right Cheek | Accuracy | 0.0522 | b = 11, c = 18 | p = 0.2005 | Fail to Reject |  |
| High | Left Cheek vs. Right Cheek | Macro Precision | 0.0629 | mean diff = +0.0588 | 99.89% CI: [-0.1018, +0.2444] | Fail to Reject |  |
| High | Left Cheek vs. Right Cheek | Macro Recall | 0.0263 | mean diff = +0.0265 | 99.89% CI: [-0.0475, +0.1100] | Fail to Reject |  |
| High | Left Cheek vs. Right Cheek | Macro F1-Score | 0.0297 | mean diff = +0.0268 | 99.89% CI: [-0.0710, +0.1241] | Fail to Reject |  |
| High | Left Cheek vs. Jawline | Accuracy | 0.0299 | b = 15, c = 19 | p = 0.4996 | Fail to Reject |  |
| High | Left Cheek vs. Jawline | Macro Precision | 0.0094 | mean diff = +0.0140 | 99.89% CI: [-0.1448, +0.1639] | Fail to Reject |  |
| High | Left Cheek vs. Jawline | Macro Recall | 0.0254 | mean diff = +0.0254 | 99.89% CI: [-0.0541, +0.1276] | Fail to Reject |  |
| High | Left Cheek vs. Jawline | Macro F1-Score | 0.0410 | mean diff = +0.0430 | 99.89% CI: [-0.0702, +0.1587] | Fail to Reject |  |
| High | Left Cheek vs. Nose Bridge | Accuracy | 0.0224 | b = 9, c = 12 | p = 0.5235 | Fail to Reject |  |
| High | Left Cheek vs. Nose Bridge | Macro Precision | -0.0447 | mean diff = -0.0481 | 99.89% CI: [-0.1844, +0.0939] | Fail to Reject |  |
| High | Left Cheek vs. Nose Bridge | Macro Recall | 0.0431 | mean diff = +0.0429 | 99.89% CI: [-0.0243, +0.1352] | Fail to Reject |  |
| High | Left Cheek vs. Nose Bridge | Macro F1-Score | -0.0109 | mean diff = -0.0122 | 99.89% CI: [-0.1089, +0.0654] | Fail to Reject |  |
| High | Left Cheek vs. Full Face | Accuracy | 0.1642 | b = 12, c = 34 | p = 0.001089 | Reject | Full Face |
| High | Left Cheek vs. Full Face | Macro Precision | -0.0075 | mean diff = -0.0119 | 99.89% CI: [-0.1514, +0.0901] | Fail to Reject |  |
| High | Left Cheek vs. Full Face | Macro Recall | 0.0599 | mean diff = +0.0598 | 99.89% CI: [-0.0210, +0.1380] | Fail to Reject |  |
| High | Left Cheek vs. Full Face | Macro F1-Score | 0.0426 | mean diff = +0.0404 | 99.89% CI: [-0.0678, +0.1088] | Fail to Reject |  |
| High | Right Cheek vs. Jawline | Accuracy | -0.0224 | b = 24, c = 21 | p = 0.6587 | Fail to Reject |  |
| High | Right Cheek vs. Jawline | Macro Precision | -0.0535 | mean diff = -0.0451 | 99.89% CI: [-0.2382, +0.1266] | Fail to Reject |  |
| High | Right Cheek vs. Jawline | Macro Recall | -0.0009 | mean diff = -0.0007 | 99.89% CI: [-0.1043, +0.1128] | Fail to Reject |  |
| High | Right Cheek vs. Jawline | Macro F1-Score | 0.0113 | mean diff = +0.0167 | 99.89% CI: [-0.1193, +0.1382] | Fail to Reject |  |
| High | Right Cheek vs. Nose Bridge | Accuracy | -0.0299 | b = 16, c = 12 | p = 0.4583 | Fail to Reject |  |
| High | Right Cheek vs. Nose Bridge | Macro Precision | -0.1076 | mean diff = -0.1070 | 99.89% CI: [-0.2691, +0.0288] | Fail to Reject |  |
| High | Right Cheek vs. Nose Bridge | Macro Recall | 0.0167 | mean diff = +0.0164 | 99.89% CI: [-0.0709, +0.1200] | Fail to Reject |  |
| High | Right Cheek vs. Nose Bridge | Macro F1-Score | -0.0406 | mean diff = -0.0389 | 99.89% CI: [-0.1336, +0.0317] | Fail to Reject |  |
| High | Right Cheek vs. Full Face | Accuracy | 0.1119 | b = 10, c = 25 | p = 0.01133 | Fail to Reject |  |
| High | Right Cheek vs. Full Face | Macro Precision | -0.0705 | mean diff = -0.0696 | 99.89% CI: [-0.2239, +0.0466] | Fail to Reject |  |
| High | Right Cheek vs. Full Face | Macro Recall | 0.0336 | mean diff = +0.0338 | 99.89% CI: [-0.0481, +0.1015] | Fail to Reject |  |
| High | Right Cheek vs. Full Face | Macro F1-Score | 0.0129 | mean diff = +0.0141 | 99.89% CI: [-0.0840, +0.0776] | Fail to Reject |  |
| High | Jawline vs. Nose Bridge | Accuracy | -0.0075 | b = 20, c = 19 | p = 0.8746 | Fail to Reject |  |
| High | Jawline vs. Nose Bridge | Macro Precision | -0.0541 | mean diff = -0.0625 | 99.89% CI: [-0.1951, +0.1000] | Fail to Reject |  |
| High | Jawline vs. Nose Bridge | Macro Recall | 0.0176 | mean diff = +0.0174 | 99.89% CI: [-0.0975, +0.1245] | Fail to Reject |  |
| High | Jawline vs. Nose Bridge | Macro F1-Score | -0.0519 | mean diff = -0.0556 | 99.89% CI: [-0.1673, +0.0697] | Fail to Reject |  |
| High | Jawline vs. Full Face | Accuracy | 0.1343 | b = 18, c = 36 | p = 0.01445 | Fail to Reject |  |
| High | Jawline vs. Full Face | Macro Precision | -0.0169 | mean diff = -0.0254 | 99.89% CI: [-0.1512, +0.1061] | Fail to Reject |  |
| High | Jawline vs. Full Face | Macro Recall | 0.0345 | mean diff = +0.0348 | 99.89% CI: [-0.0862, +0.1270] | Fail to Reject |  |
| High | Jawline vs. Full Face | Macro F1-Score | 0.0016 | mean diff = -0.0024 | 99.89% CI: [-0.1170, +0.1147] | Fail to Reject |  |
| High | Nose Bridge vs. Full Face | Accuracy | 0.1418 | b = 13, c = 32 | p = 0.004534 | Fail to Reject |  |
| High | Nose Bridge vs. Full Face | Macro Precision | 0.0371 | mean diff = +0.0360 | 99.89% CI: [-0.0747, +0.1141] | Fail to Reject |  |
| High | Nose Bridge vs. Full Face | Macro Recall | 0.0169 | mean diff = +0.0170 | 99.89% CI: [-0.0736, +0.1048] | Fail to Reject |  |
| High | Nose Bridge vs. Full Face | Macro F1-Score | 0.0535 | mean diff = +0.0524 | 99.89% CI: [-0.0125, +0.1308] | Fail to Reject |  |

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
| H03 — Accuracy | Cochran's Q per bin vs. alpha = 0.0167; post-hoc McNemar's mid-p vs. alpha = 0.0011 | Low, Medium, High (significant pairs: Low 7, Medium 9, High 2) | Reject H0 |
| H03 — Macro Precision | Pairwise 99.89% BCa CIs (per bin) exclude / include zero | Low, Medium, High (significant pairs: Low 6, Medium 7, High 1) | Reject H0 |
| H03 — Macro Recall | Pairwise 99.89% BCa CIs (per bin) exclude / include zero | Low, Medium (significant pairs: Low 6, Medium 2, High 0) | Reject H0 |
| H03 — Macro F1-Score | Pairwise 99.89% BCa CIs (per bin) exclude / include zero | Low, Medium, High (significant pairs: Low 8, Medium 6, High 2) | Reject H0 |

Decision rule for H01/H02 (any bin / pair significant -> reject) is this script's reading of the manuscript; confirm with the adviser.
