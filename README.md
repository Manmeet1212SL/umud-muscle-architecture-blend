# UMUD Challenge: muscle architecture blend

Code for team "Manmeet Singh Lailar" in the Kaggle competition
[UMUD Challenge: Muscle Architecture in Ultrasound Data](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data).
For each B-mode ultrasound image it predicts the pennation angle `pa_deg`, the fascicle length `fl_mm` and the muscle
thickness `mt_mm`. Licence: GPL-3.0-only (`LICENSE`), except `src/umud_blend/n55.py` (Apache-2.0). Third-party material:
`THIRD_PARTY_NOTICES.md`.

| File | Public | Private |
|---|---|---|
| Submitted: `blend_ours0.41_pub0215.csv` | 0.19165 | 0.23080 |
| Earlier version of this repository (verified zip, late submission `umud_rebuild_v2_nogroup.csv`) | 0.20325 | 0.24130 |
| Integrated experiment (adds the Eason and Mawra rebuilds; scored with our side code) | 0.19674 | 0.23682 |
| This repository, end to end from raw images (late submission) | 0.19674 | 0.23682 |

The last row is this code run from raw images on a Kaggle T4 GPU (31 minutes), blended with the public member and
submitted late. It scored the same as the integrated experiment; the two files differ by 0.00 deg / 0.00 mm / 0.00 mm on
average, largest single difference 0.04 mm FL. See `MODEL_SUMMARY.md`. On a 10-core CPU laptop the same run takes about
4 to 5 hours.

The remaining difference to the submitted file is the part that no public code can generate; see
"Difference from the submitted file".

## Method

The prediction is `0.41 x ours + 0.59 x public` per image and per target, clipped to PA 5-45 deg, FL 30-200 mm, MT 10-50 mm.

**Public member (59%).** The GPL-3.0 solution "UMUD geometry-first solution LB 0.215" by Gaddam ShivaTeja, run unchanged,
plus its five declared scanner constants (`src/umud_blend/cli.py`, `PUBLIC_CONSTANTS`).

**Our member (41%).** Seven measurement tables from raw images (`src/umud_blend/members.py`), all from the same
probability maps of four network families: our 5-fold ResNet-34 U-Net (`r34`), our 5-fold EfficientNet-B3 U-Net
(`eff`), watehell's public ResNet-34 pair (`ref`), and prvsiyan's public 5-fold ResNet-34 U-Net (`prv`).

| Member | Networks | Geometry |
|---|---|---|
| `gate2` | 0.6 r34 + 0.4 ref | watehell's segment geometry, run pooling, texture angle, MT/sin(PA) term |
| `gate3` | 0.6 ref + 0.4 eff | threshold cascade, frame inheritance within videos, texture angle, MT/sin(PA) term, smoothing |
| `gate4` | r34, eff, ref | dual-paradigm geometry per family, plus a square-pixel branch; 0.7 / 0.3 |
| `gate5` | r34, eff, ref | as `gate4` with per-target family weights (`src/umud_blend/gate5.py`) |
| `watehell` | ref | watehell's public geometry |
| `eason` | ref | rebuild of easonyanyan's geometry (`src/umud_blend/eason.py`): pixel scale, PCA fascicle angle, inner-border MT/FL, video median pooling |
| `mawra` | ref and prv | rebuild of Mawra Musawar's texture angle and MT/sin(PA) term as two network sets averaged 0.5 / 0.5 (`src/umud_blend/mawra_dual.py`) |

These are combined in the order that built the submission (`src/umud_blend/chain.py`, weights in `configs/blend.json`):

1. consensus = per-target weighted mean of `gate4`, `gate3`, `gate2`;
2. table blend = 0.35 `watehell` + 0.245 `eason` + 0.30 `mawra`, rescaled by their sum (Vera's table is omitted; see below);
3. three mixes of consensus and table blend with fixed per-target weights; in one, FL falls back to the table blend
   where the two differ by more than 15 mm;
4. `gate5`, with FL above 120 mm replaced by the consensus FL;
5. per-image median of the four;
6. plus the N55 supported-depth change: PA and FL from a bounded minus an unbounded depth fit, averaged over
   watehell's pair and prvsiyan's public 5-fold models (`src/umud_blend/n55.py`);
7. global constants: FL x 1.007489, MT + 0.2 mm, PA + 0.75 deg;
8. the host's scale rule for stretched Telemed 1200x800 frames (thread 755167: aspect (1200/1088)/(800/644)), applied as
   a PA change and an FL ratio measured with our r34 maps.

Scale comes from each image: rulers, OCR of the depth label, the Lumify icon. In the `eason` member, video frames are
grouped by image similarity over all pairs of same-size frames.
No step reads file names or depends on input order: renamed, shuffled inputs give identical output
(`tests/test_chain.py`, `tests/test_members.py`).

## Run

Rebuilt on a laptop: Intel Core i7-1355U (10 cores), 16 GB RAM, no GPU, Windows 11, Python 3.13 (`pyproject.toml`
needs 3.12 or later). Exact package versions: `requirements.txt`. On that CPU the N55 step alone takes about
40 minutes for the 309 test images; a GPU is much faster.

```bash
pip install -r requirements.txt
pip install --no-deps --ignore-requires-python rapidocr-onnxruntime==1.4.4   # Python 3.13 only; see entry_points.md
```

Networks in `WEIGHTS/`:
- `r34`, `eff`: our 5-fold models, trained by the two notebooks in `training/` (Kaggle `manmeetsinghlailar/umud-gate-2-train-5fold` and `umud-gate-3-train-5fold`). They are published as the files `umud_weights_r34.zip` and `umud_weights_eff.zip` (SHA-256 in `SHA256SUMS.txt`) in the GitHub release `weights-v1` of this repository; unzip each into `WEIGHTS/r34/` and `WEIGHTS/eff/`. Licence CC BY-NC-SA 4.0, because they were trained on the competition data (`THIRD_PARTY_NOTICES.md`).
- `ref`: the two files of the Kaggle dataset `watehell/umud-r34-unet-weights` (CC BY-NC-SA 4.0)
- `prvsiyan`: the ten files of the Kaggle dataset `prvsiyan/umud-r34-5fold-unet-weights` (CC BY-NC 4.0); used by the N55 step and as the second set of `mawra`

```bash
PYTHONPATH=src python -m umud_blend ours --images IMAGES --weights WEIGHTS --out ours.csv --members-dir members
```

Public member: train its networks with the six kernels in `public_member/kernels` (order 1-6; 5 needs 1 and 2, 6 needs 4),
then run its `measure` and `build` stages on the maps (its README, "End to end from the raw images"), then:

```bash
PYTHONPATH=src python -m umud_blend public --build-csv final_A.csv --layout-csv test_layout.csv --out public.csv
PYTHONPATH=src python -m umud_blend blend --ours ours.csv --public public.csv --out submission.csv
```

Tests: `PYTHONPATH=src python -m pytest -q` (38 tests, about two minutes).

## Difference from the submitted file

Three inputs of the submitted file cannot be generated exactly by public code:

| Input | Status here | Share of the submitted file (PA / FL / MT) |
|---|---|---|
| easonyanyan "LB 0.374" table | rebuilt from watehell's networks and geometry; his private networks are not available, so the rebuild differs from his table by about 1.8 deg / 7.8 mm / 0.53 mm | 7.0% / 7.3% / 2.3% |
| dreaddevelopment "Vera LB 0.45134" table | not reproducible (a pasted table built on an unnamed baseline); omitted | 2.8% / 3.1% / 1.1% |
| Mawra Musawar "LB 0.306" table | rebuilt as two network sets (`ref` and `prv`), averaged; her private 5-fold ensemble is not available | half of 8.6% / 8.9% / 3.0% |

Shares are measured by perturbing each input in the submitted chain. With Vera omitted, the table blend rescales the
remaining three by their sum (0.35, 0.245, 0.30). No weight was fitted to the submitted file.

One step was removed: the submitted file pulled PA and FL 25% toward the median of groups of consecutive similar rows
in file-name order. It depends on input order (rule 2.9.b), so it is gone; removing it changed the private score from
0.24100 to 0.24130 in the earlier version.

The per-image difference table of the earlier version (0.215 deg / 1.17 mm / 0.015 mm mean against the submitted file)
does not apply to this version, because the Eason and Mawra rebuilds change the table blend; it has not been re-measured.

Check of each part: fed the original intermediate tables, `chain.build` reproduces our submitted member to
0.0005 deg / 0.034 mm / 0.0003 mm on average; from raw images, `gate2` matches its submitted run exactly, `gate5`
gives the submitted median to 0.033 mm FL, the N55 change matches to 0.001 deg / 0.002 mm, the Telemed change to
0.001 deg. The public member was run from its own stored measurement tables; retraining its networks will add a
further difference, not yet measured.

Two changes against the code that made the submission, both for new data: the scanner is read from pixels, not from
the file extension; and a ruler with only 3 or 4 visible ticks is no longer read at half its spacing (on the test set this
moves 7 scales by at most 0.24%).

## Leaderboard use

All weights and constants in `configs/blend.json` were chosen during the competition, several with public-leaderboard
scores: the 0.41 blend weight, the member and mix weights, the two FL limits, FL x 1.007489, MT + 0.2 mm, PA + 0.75 deg,
and the public member's five scanner constants (declared by its author). All are global. Nothing is set per image or
per video.
