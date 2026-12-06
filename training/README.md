# Training of our own networks (`r34`, `eff`)

Licence: GPL-3.0-only (the repository licence). These are the two Kaggle notebooks exactly as run, downloaded from the
team account on 6 Dec 2026 (`manmeetsinghlailar/umud-gate-2-train-5fold` and `umud-gate-3-train-5fold`).

| Notebook | Trains | Output |
|---|---|---|
| `umud-gate-2-train-5fold.ipynb` | `r34`: 5-fold ResNet-34 U-Net, aponeurosis and fascicle, 384x576 input | `apo_resnet34_384x576_f{0-4}.pt`, `fasc_resnet34_384x576_f{0-4}.pt` -> `WEIGHTS/r34/` |
| `umud-gate-3-train-5fold.ipynb` | `eff`: 5-fold EfficientNet-B3 U-Net, same targets | `apo_effnetb3_384x576_f{0-4}.pt`, `fasc_effnetb3_384x576_f{0-4}.pt` -> `WEIGHTS/eff/` |

- **Data:** the competition's own training images and masks (`apo_imgs_v1` and the fascicle set in the competition
  data) and nothing else. Folds are grouped by an image hash so that frames of one video stay in one fold.
- **Initialisation:** ImageNet-pretrained encoder weights downloaded by `segmentation-models-pytorch` / `timm` at start.
- **Environment:** Kaggle GPU notebook (Tesla T4), internet on to install `segmentation-models-pytorch`,
  `rapidocr-onnxruntime` and `albumentations`. Each notebook finds the data under `/kaggle/input`.
- **Randomness:** the fold split uses `np.random.seed(42)`. Network weights, data loading and augmentation are not
  seeded, and no deterministic-CUDA flags are set, so retraining gives networks close to ours, not identical ones.
- Each notebook also writes its own test-set CSV as a check; neither uses the test images for training.
