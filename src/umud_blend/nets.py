# SPDX-License-Identifier: GPL-3.0-only
"""Load the U-Nets and turn one grey image into (aponeurosis, fascicle) probability maps."""
from pathlib import Path

import cv2
import numpy as np


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(path):
    import segmentation_models_pytorch as smp
    import torch
    c = torch.load(path, map_location="cpu", weights_only=True)
    m = smp.Unet(c["encoder"], encoder_weights=None, in_channels=1, classes=1)
    m.load_state_dict({k: v.float() for k, v in c["state"].items()})
    return m.to(_device()).eval(), tuple(c["size"])


def predict_tta(model, size, gray):
    import torch
    oh, ow = size
    x = cv2.resize(gray, (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    with torch.no_grad():
        xt = torch.from_numpy(x)[None, None].to(_device())
        p = (torch.sigmoid(model(xt)) + torch.sigmoid(model(xt.flip(-1))).flip(-1)) / 2.0
    return p[0, 0].cpu().numpy()


def family(apo_paths, fasc_paths):
    """A function gray -> (apo map, fascicle map), averaged over the given checkpoints."""
    if not apo_paths or len(apo_paths) != len(fasc_paths):
        raise ValueError(f"need matching checkpoints, got {len(apo_paths)} apo and {len(fasc_paths)} fascicle")
    apo = [load_checkpoint(p) for p in apo_paths]
    fas = [load_checkpoint(p) for p in fasc_paths]
    return lambda g: (np.mean([predict_tta(m, s, g) for m, s in apo], axis=0),
                      np.mean([predict_tta(m, s, g) for m, s in fas], axis=0))


def load_families(weights):
    """weights/{r34,eff,ref}: our 5-fold ResNet-34, our 5-fold EfficientNet-B3, watehell's public pair;
    weights/prvsiyan (all ten files averaged) is the family `prv`."""
    weights = Path(weights)
    dirs = {"r34": "r34", "eff": "eff", "ref": "ref", "prv": "prvsiyan"}
    return {k: family(sorted((weights / d).glob("apo*.pt")), sorted((weights / d).glob("fasc*.pt")))
            for k, d in dirs.items()}


def load_folds(weights):
    """weights/prvsiyan: prvsiyan's public 5-fold ResNet-34 models, one family per fold (the N55 step)."""
    d = Path(weights) / "prvsiyan"
    return [family(sorted(d.glob(f"apo*_f{k}.pt")), sorted(d.glob(f"fasc*_f{k}.pt"))) for k in range(5)]
