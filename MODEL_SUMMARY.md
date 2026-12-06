# Model summary

Team "Manmeet Singh Lailar" (Manmeet Singh Lailar and Tanisi). Competition: UMUD Challenge, muscle architecture in
ultrasound data.

## 1. Overview

From a B-mode ultrasound image, predict pennation angle (PA, deg), fascicle length (FL, mm) and muscle thickness
(MT, mm). Score = mean of MAE_PA/6, MAE_FL/12 and MAE_MT/3 (lower is better).

| File | Public | Private |
|---|---|---|
| Submitted file (provisional 3rd place) | 0.19165 | 0.23080 |
| Earlier repository version (verified zip, late submission) | 0.20325 | 0.24130 |
| Integrated experiment (same chain plus the Eason and Mawra rebuilds, run with our side code) | 0.19674 | 0.23682 |
| **This repository, end to end from raw images (late submission)** | **0.19674** | **0.23682** |

The last row is this exact code, run from the raw images on a Kaggle T4 GPU (6 Dec 2026, 31 minutes, GPU in place of CPU
for the networks), blended with the public member and submitted late. It scored the same as the integrated experiment
above, and the two files differ by 0.00 deg PA, 0.00 mm FL and 0.00 mm MT on average (largest single difference 0.04 mm
FL). The earlier version in the second row ran this repository's chain without the two rebuilds.

The final prediction is `0.41 x ours + 0.59 x public` per image and per target, clipped to PA 5-45 deg, FL 30-200 mm,
MT 10-50 mm. "Public" is the GPL-3.0 notebook "UMUD geometry-first solution LB 0.215" (Gaddam ShivaTeja), run unchanged.
"Ours" is a chain of measurements taken from segmentation maps.

## 2. Problem and data

Input: 309 test images (single frames and video frames) from several scanners, with the depth scale printed in the image
(ruler ticks, a depth label read by OCR, or the Lumify icon). Training data: the competition training set only. No
external labelled data. Scale is read per image from pixels; nothing reads file names or depends on input order
(competition rule 2.9.b), and this is covered by tests on renamed and shuffled inputs.

## 3. Models

Segmentation of the two aponeuroses and the fascicles, then hand-written geometry.

| Name | What | Source | Licence |
|---|---|---|---|
| `r34` | 5-fold ResNet-34 U-Net, trained by us | our Kaggle notebook `umud-gate-2-train-5fold` | ours |
| `eff` | 5-fold EfficientNet-B3 U-Net, trained by us | our Kaggle notebook `umud-gate-3-train-5fold` | ours |
| `ref` | ResNet-34 U-Net pair | watehell, Kaggle dataset | CC BY-NC-SA 4.0 |
| `prvsiyan` | ten files, 5 folds of ResNet-34 U-Net | prvsiyan, Kaggle dataset | CC BY-NC 4.0 |
| public member | six networks | Gaddam ShivaTeja, `public_member/kernels` | GPL-3.0 |

Our two network sets are trained by the notebooks in `training/` (competition training data only, ImageNet-pretrained
encoder initialisation from `segmentation-models-pytorch` / `timm`, 5 group-aware folds).

Geometry: fit both aponeuroses, extrapolate each fascicle segment to both, read PA against the deep aponeurosis, FL from
the extrapolated segment, MT as the distance between the aponeuroses. A depth-fit change (N55) and a rule for stretched
Telemed frames (host thread 755167) are applied last.

## 4. Ensemble

Six measurement tables are built from the same maps, then combined by a fixed chain
(`src/umud_blend/chain.py`, weights in `configs/blend.json`):

1. consensus = weighted mean of `gate4`, `gate3`, `gate2`;
2. table blend of three independently built tables, 0.35 `watehell`, 0.245 `eason` (rebuilt), 0.30 `mawra` (rebuilt,
   two network sets averaged), rescaled by their sum;
3. three mixes of consensus and table blend with fixed per-target weights; in one, FL falls back to the table blend
   where the two differ by more than 15 mm;
4. `gate5`, FL above 120 mm replaced by the consensus FL;
5. per-image median of the four;
6. plus the N55 supported-depth change;
7. global constants: FL x 1.007489, MT + 0.2 mm, PA + 0.75 deg;
8. the Telemed rule;
9. 0.41 / 0.59 blend with the public member.

## 5. What was rebuilt, and what was not

The submitted file used three tables that no public code generates. This repository now rebuilds two of them from
public networks and geometry, and omits the third.

| Input | Share of the submitted file (PA / FL / MT) | Status here |
|---|---|---|
| easonyanyan "LB 0.374" | 7.0 / 7.3 / 2.3% | Rebuilt from watehell's networks and geometry. Differs from his table by about 1.8 deg PA, 7.8 mm FL, 0.53 mm MT. His private weights are not available. |
| Mawra Musawar "LB 0.306" | half of 8.6 / 8.9 / 3.0% (the private half) | Rebuilt as two network sets (`ref`, and `prvsiyan` 5-fold) averaged 0.5 / 0.5. |
| dreaddevelopment "Vera LB 0.45134" | 2.8 / 3.1 / 1.1% | Not reproducible: the notebook is a pasted table with no method. Omitted, and the other weights rescaled. |

No weight was fitted to the submitted file or to the test set for these rebuilds. The integrated experiment was scored
once, after the competition, to measure the effect; it is a measurement, not a tuning step.

## 6. What did not work or was rejected

- A first Eason rebuild that reached a closer match to his table by reading information it should not have had was
  rejected as leakage and rewritten from geometry only.
- Reconstructing Eason's private network weights from his table: judged infeasible (underdetermined).
- Geometry changes proposed in an internal audit were not adopted.
- The grouping step of the submitted file, which pulled PA and FL 25% toward the median of consecutive similar rows in
  file-name order. It depends on input order (rule 2.9.b), so it was removed; the video-frame grouping inside the Eason
  rebuild is rewritten to compare all pairs of same-size frames, with no ordering.

## 7. Disclosures

1. **Leaderboard use.** Global constants and blend weights in `configs/blend.json` were chosen during the competition,
   several with public-leaderboard scores. None is set per image or per video.
2. **Licences.** `ref` (CC BY-NC-SA) and `prvsiyan` (CC BY-NC) weights are derived from competition data under a
   non-commercial licence. They are used and not redistributed; see `THIRD_PARTY_NOTICES.md` (rules 2.6.b, 3.6.c, 3.9.b).
   A possible remedy is to train our own replacements. Our own `r34` and `eff` weights are published with the repository
   under CC BY-NC-SA 4.0 for the same reason (trained on the competition data).
3. **Not reproduced.** Vera's table, and the exact private parts of Eason's and Mawra's. The repository scores lower than
   the submitted file by the gap in the table above.
4. **Public member.** Run from its own stored measurement tables; retraining its networks will add a difference that has
   not been measured.
5. **Randomness.** The inference chain has no random draws. The public member's training scripts seed Python, NumPy and
   PyTorch (seeds 42 and 20261021) but set no deterministic-CUDA flags. Our own training notebooks seed only the fold
   split (`np.random.seed(42)`). Retraining therefore gives networks close to ours, not identical ones.

## 8. Code and acknowledgements

`README.md` (run steps), `entry_points.md` (commands), `THIRD_PARTY_NOTICES.md` (licences, checked 5 Dec 2026).
Thanks to the authors of the public notebooks and datasets we built on: Gaddam ShivaTeja, watehell, Mawra Musawar,
prvsiyan, easonyanyan and dreaddevelopment.
