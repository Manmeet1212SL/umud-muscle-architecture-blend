# SPDX-License-Identifier: GPL-3.0-only
"""The four measurement members of the blend, from raw images. Nothing here reads a file name."""
from pathlib import Path

import numpy as np
import pandas as pd

from . import geometry as geo
from . import eason, mawra_dual, runs, scale
from .blend import COLS, RANGES

SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def list_images(folder):
    files = [p for p in sorted(Path(folder).iterdir()) if p.suffix.lower() in SUFFIXES]
    if not files:
        raise ValueError(f"no images in {folder}")
    return files


class Batch:
    """Images, scales and video runs of one input folder, in an order fixed by pixel content."""

    def __init__(self, files, families, log=lambda msg: None):
        self.files = runs.content_order(files)
        self.gray = [runs.read_gray(p) for p in self.files]
        self.scale = scale.measure_scales(self.files)
        log(f"scales read for {len(self.files)} images, {int((self.scale.scale_src == 'fallback').sum())} by fallback")
        self.run = runs.groups_from_hashes([runs.dhash(g) for g in self.gray])
        self.maps = {k: [] for k in families}
        for i, g in enumerate(self.gray):
            for k, net in families.items():
                self.maps[k].append(net(g))
            if (i + 1) % 25 == 0:
                log(f"maps {i + 1}/{len(self.files)}")

    def mean_maps(self, weights):
        total = sum(weights.values())
        return [tuple(sum(w * self.maps[k][i][j] for k, w in weights.items()) / total for j in (0, 1))
                for i in range(len(self.files))]

    def px(self, i, aspect=None):
        sc = self.scale.iloc[i]
        sx = sc.sx if aspect is None else sc.sy * aspect
        return sx, sc.sy

    def mm(self, i, maps, sx, sy):
        (H, W), (h, w) = self.gray[i].shape, maps[i][0].shape
        return (W / w) / sx, (H / h) / sy


def _inherit(rows, run, remeasure):
    """A frame without an aponeurosis pair borrows the pair of the first frame of its run that has one."""
    for r in set(run):
        idx = [i for i in range(len(rows)) if run[i] == r]
        have = [rows[i]["apo"] for i in idx if rows[i]["apo"] is not None]
        for i in idx:
            if rows[i]["apo"] is None and have:
                rows[i] = remeasure(i, have[0])


def _texture(b, rows, px):
    return [geo.texture_angle(b.gray[i], *px[i], rows[i]["apo"])[1] if rows[i]["apo"] is not None else np.nan
            for i in range(len(rows))]


def _pool(df, rows, tex=None):
    """One pennation angle per run from all its segments, then half weight on the run's texture angle."""
    for _, idx in df.groupby("run").groups.items():
        S = [rows[i]["segs"] for i in idx if len(rows[i]["segs"])]
        v = geo.pa_depth_fit(np.concatenate(S)[:, :4], at=0.9) if S else None
        if v is not None:
            df.loc[idx, "pa_deg"] = v
    if tex is not None:
        t = df.assign(t=tex).groupby("run").t.transform("median")
        df["pa_deg"] = np.where(t.notna(), 0.5 * df.pa_deg + 0.5 * t, df.pa_deg)


def _frame(rows, run):
    return pd.DataFrame([{c: r[c] for c in COLS} for r in rows]).assign(run=run)


def _with_sin(df, w=0.25):
    df["fl_mm"] = (1 - w) * df.fl_mm + w * df.mt_mm / np.sin(np.radians(df.pa_deg.clip(5, 45)))


def _finish(b, df):
    for c, (lo, hi) in RANGES.items():
        df[c] = df[c].clip(lo, hi)
    df = df.assign(image_id=[p.name for p in b.files])
    return df[["image_id"] + COLS].reset_index(drop=True)


def segment_member(b, weights, mode, inherit, texture, sin, smooth):
    maps = b.mean_maps(weights)
    px = [b.px(i) for i in range(len(b.files))]

    def one(i, apo=None):
        return geo.measure(*maps[i], *b.mm(i, maps, *px[i]), geo.MODES[mode], apo=apo)

    rows = [one(i) for i in range(len(b.files))]
    if inherit:
        _inherit(rows, b.run, one)
    df = _frame(rows, b.run)
    _pool(df, rows, _texture(b, rows, px) if texture else None)
    if sin:
        _with_sin(df)
    if smooth:
        df = runs.smooth(df, smooth)
    return df


def _dual_family(b, fam, square):
    maps = b.maps[fam]
    px = [b.px(i, 1.0 if square else None) for i in range(len(b.files))]

    def one(i, apo=None):
        return geo.measure_dual(*maps[i], *b.mm(i, maps, *px[i]), b.scale.layout.iloc[i], apo=apo)

    rows = [one(i) for i in range(len(b.files))]
    _inherit(rows, b.run, one)
    df = _frame(rows, b.run)
    _pool(df, rows, _texture(b, rows, px))
    return df


def gate4_member(b):
    an = {k: _dual_family(b, k, False) for k in ("r34", "eff", "ref")}
    iso = {k: _dual_family(b, k, True) for k in ("r34", "eff")}
    df = an["r34"].copy()
    for c in COLS:
        a = 0.40 * an["r34"][c] + 0.40 * an["eff"][c] + 0.20 * an["ref"][c]
        df[c] = 0.70 * a + 0.30 * 0.5 * (iso["r34"][c] + iso["eff"][c])
    return runs.smooth(df, 0.25)


def _gate5_family(b, fam, square):
    """Cell 7 of umud-gate-5-tri-infer, extract_measurements_for_map_set."""
    from . import gate5 as g5
    maps = b.maps[fam]
    px = [b.px(i, 1.0 if square else None) for i in range(len(b.files))]

    def one(i, apo=None):
        return g5.measure_dual_paradigm(*maps[i], *b.mm(i, maps, *px[i]), layout=b.scale.layout.iloc[i],
                                        fl_factor=0.92, apo=apo)

    rows = [one(i) for i in range(len(b.files))]
    _inherit(rows, b.run, one)
    df = _frame(rows, b.run)
    tex = [g5.texture_angle(b.gray[i], *px[i], rows[i]["apo"])[1] if rows[i]["apo"] is not None else np.nan
           for i in range(len(rows))]
    for _, idx in df.groupby("run").groups.items():
        S = [rows[i]["segs"] for i in idx if len(rows[i]["segs"])]
        v = g5.pa_depth_fit(np.concatenate(S), at=0.9) if S else None
        if v is not None:
            df.loc[idx, "pa_deg"] = v
    t = df.assign(t=tex).groupby("run").t.transform("median")
    df["pa_deg"] = np.where(t.notna(), 0.5 * df.pa_deg + 0.5 * t, df.pa_deg)
    return df


def gate5_member(b):
    """Gate 5 version 2 as run on Kaggle: its ResNeXt-50 models failed to load, so the no-ResNeXt branch."""
    r34, eff, ref = (_gate5_family(b, k, False) for k in ("r34", "eff", "ref"))
    an = r34.copy()
    an["pa_deg"] = 0.45 * eff.pa_deg + 0.45 * r34.pa_deg + 0.10 * ref.pa_deg
    an["fl_mm"] = 0.74 * eff.fl_mm + 0.21 * r34.fl_mm + 0.05 * ref.fl_mm
    an["mt_mm"] = 0.94 * eff.mt_mm + 0.06 * r34.mt_mm
    iso_r, iso_e = _gate5_family(b, "r34", True), _gate5_family(b, "eff", True)
    df = an.copy()
    for c in COLS:
        df[c] = 0.70 * an[c] + 0.30 * 0.5 * (iso_r[c] + iso_e[c])
    return runs.smooth(df, 0.25)


def host_aspect(row):
    return scale.TELEMED_1200_HOST_ASPECT if row.layout == "telemed" and row.w == 1200 else None


def _single(b, i, maps, sx, sy):
    """One image on its own (no runs, pooling or smoothing), Gate 2 geometry with the 0.25 aponeurosis mass filter,
    as code/offline_bench.py run(..., apo_mass=0.25)."""
    pa_map, pf_map = maps[i]
    (H0, W0), (h, w) = b.gray[i].shape, pa_map.shape
    mx, my = (W0 / w) / sx, (H0 / h) / sy
    mode = geo.MODES["prob_avg"]
    m = geo.measure(pa_map, pf_map, mx, my, mode, apo=geo.apo_curves(pa_map, mx, my, mode, min_rel_mass=0.25))
    pa, fl, mt = m["pa_deg"], m["fl_mm"], m["mt_mm"]
    if m.get("apo") is not None:
        t = geo.texture_angle(b.gray[i], sx, sy, m["apo"])[1]
        if np.isfinite(t):
            pa = 0.5 * pa + 0.5 * t
    fl = 0.75 * fl + 0.25 * mt / np.sin(np.radians(np.clip(pa, 5, 45)))
    return np.clip(pa, 5, 45), np.clip(fl, 30, 200)


def telemed_correction(b):
    """PA change (degrees) and FL ratio from the host-aspect rule on the stretched Telemed frames; 0 and 1 elsewhere.

    As submitted: our Gate 2 5-fold ResNet-34 maps, each image measured alone at the decoded aspect and at the
    host aspect (code/telemed_aspect.py), the change applied on top of the blend.
    """
    dpa, rfl = np.zeros(len(b.files)), np.ones(len(b.files))
    for i in range(len(b.files)):
        sc = b.scale.iloc[i]
        a = host_aspect(sc)
        if a is None:
            continue
        pa0, fl0 = _single(b, i, b.maps["r34"], sc.sx, sc.sy)
        pa1, fl1 = _single(b, i, b.maps["r34"], sc.sy * a, sc.sy)
        dpa[i], rfl[i] = pa1 - pa0, fl1 / fl0
    return pd.Series(dpa), pd.Series(rfl)


def measure_all(b):
    ref = {"ref": 1.0}
    return {
        # the submitted Gate 3 run loaded watehell's pair twice (0.40 + 0.20), so it is 0.60 ref + 0.40 EfficientNet
        "gate3": segment_member(b, {"ref": 0.60, "eff": 0.40}, "prob_avg", True, True, True, 1.0),
        "gate4": gate4_member(b),
        # Gate 2 as its notebook version 5 ran (the output the submission used): no inheritance, no smoothing
        "gate2": segment_member(b, {"r34": 0.6, "ref": 0.4}, "watehell", False, True, True, 0),
        "gate5": gate5_member(b),
        "watehell": segment_member(b, ref, "watehell", False, False, False, 0),
        # reproductions of two public tables whose generating code is not public (README, "Difference from the submitted file")
        "eason": eason.member(b.files, b.gray, b.maps["ref"]),
        "mawra": mawra_dual.member(b.files, b.gray, b.scale, b.run, b.maps["ref"], b.maps["prv"]),
    }


def n55_delta(b, folds):
    """folds: five functions gray -> maps, prvsiyan's public 5-fold models one fold each."""
    from . import n55
    heads = [n55.records(b, b.maps["ref"])]
    for net in folds:
        heads.append(n55.records(b, [net(g) for g in b.gray]))
    return n55.delta(heads)


def run_all(files, families, folds, log=lambda msg: None):
    """Members (clipped, as submitted), the Telemed change (pa_deg: added degrees, fl_mm: ratio) and the N55 change."""
    b = Batch(files, families, log)
    raw = measure_all(b)
    dpa, rfl = telemed_correction(b)
    telemed = pd.DataFrame(dict(image_id=[p.name for p in b.files], pa_deg=dpa.values, fl_mm=rfl.values))
    log("members measured")
    nd = n55_delta(b, folds)
    log("supported-depth change measured")
    return {k: _finish(b, df) for k, df in raw.items()}, telemed, nd
