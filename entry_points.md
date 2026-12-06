# Entry points

All commands run from the repository root. `PYTHONPATH=src` is needed unless the package is installed (`pip install -e .`).
Python 3.12 or later. Exact package versions are in `requirements.txt`. One extra step (verified on Python 3.13.7,
Windows): `rapidocr-onnxruntime==1.4.4` declares Python below 3.13, so on 3.13 install it after the requirements with

```bash
pip install -r requirements.txt
pip install --no-deps --ignore-requires-python rapidocr-onnxruntime==1.4.4
```

On Python 3.12 it installs normally. It reads the depth label in `src/umud_blend/scale.py`.

## 1. Train the models (not redistributed)

| Model | Where it is trained | Output |
|---|---|---|
| `r34` (our 5-fold ResNet-34 U-Net) | `training/umud-gate-2-train-5fold.ipynb` (Kaggle `manmeetsinghlailar/umud-gate-2-train-5fold`); trained files in release `weights-v1`, `umud_weights_r34.zip` | `WEIGHTS/r34/` |
| `eff` (our 5-fold EfficientNet-B3 U-Net) | `training/umud-gate-3-train-5fold.ipynb` (Kaggle `manmeetsinghlailar/umud-gate-3-train-5fold`); trained files in release `weights-v1`, `umud_weights_eff.zip` | `WEIGHTS/eff/` |
| public member's six networks | `public_member/kernels/1_fascicle_unetpp` to `6_apo_v2_fix_test`, in order 1-6 (5 needs 1 and 2; 6 needs 4) | its own stored tables |

The two training notebooks are in `training/` (see `training/README.md`: data, environment, randomness); they ran on Kaggle
under the names above. `ref` (watehell) and `prvsiyan` weights are third-party
downloads: see `THIRD_PARTY_NOTICES.md`.

## 2. Our half of the blend, from raw images

```bash
PYTHONPATH=src python -m umud_blend ours --images IMAGES --weights WEIGHTS --out ours.csv --members-dir members
```

Reads every image in `IMAGES`, reads scale from the image itself, writes `ours.csv` and one table per member in `members/`.
About 40 minutes for the 309 test images on a 10-core CPU for the N55 step alone.

## 3. Public member

Run the public notebook's `measure` and `build` stages on the maps (its README, "End to end from the raw images"), then:

```bash
PYTHONPATH=src python -m umud_blend public --build-csv final_A.csv --layout-csv test_layout.csv --out public.csv
```

## 4. Final blend

```bash
PYTHONPATH=src python -m umud_blend blend --ours ours.csv --public public.csv --out submission.csv
```

`submission.csv` has columns `image_id, pa_deg, fl_mm, mt_mm`, clipped to PA 5-45, FL 30-200, MT 10-50.

## 5. Tests

```bash
PYTHONPATH=src python -m pytest -q
```

38 tests, about two minutes. They include a check that renamed, shuffled input gives identical output.

## Not in this repository

The submitted file also used predictions from two public notebooks whose generating code is not public (easonyanyan,
dreaddevelopment). They are not reproduced here. See `README.md`, "Difference from the submitted file".
