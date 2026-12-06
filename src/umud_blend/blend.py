# SPDX-License-Identifier: GPL-3.0-only
"""Final blend of our half and the public half. All weights and constants are global and live in configs/blend.json."""
import json
from pathlib import Path

import pandas as pd

COLS = ["pa_deg", "fl_mm", "mt_mm"]
RANGES = {"pa_deg": (5, 45), "fl_mm": (30, 200), "mt_mm": (10, 50)}
CONFIG = Path(__file__).resolve().parents[2] / "configs" / "blend.json"


def load_config(path=CONFIG):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _aligned(frames):
    ids = list(frames[0].image_id)
    out = []
    for f in frames:
        if set(f.image_id) != set(ids) or len(f) != len(ids):
            raise ValueError("members cover different images")
        out.append(f.set_index("image_id").loc[ids, COLS])
    return ids, out


def final(our, public, cfg):
    ids, (a, b) = _aligned([our, public])
    w = cfg["ours_weight"]
    out = w * a + (1 - w) * b
    for c, (lo, hi) in RANGES.items():
        out[c] = out[c].clip(lo, hi)
    return out.round(3).reset_index()
