# SPDX-License-Identifier: GPL-3.0-only
"""Pixel-to-mm scale and scanner layout, read from each image.

Ruler, OCR and icon readers are from the public notebooks of watehell and mawramusawwar (THIRD_PARTY_NOTICES.md).
Changes here: the layout comes from pixels (no file extension), and an unreadable scale falls back to a median
instead of stopping the run.
"""
import re

import cv2
import numpy as np
import pandas as pd

SIEMENS_ASPECT = (1200 / 1152) / (800 / 864)
TELEMED_1200_HOST_ASPECT = (1200 / 1088) / (800 / 644)  # host, thread 755167: measured on the original frame
FALLBACK_PX_PER_MM = 13.5  # shortcut: used only if no image of that scanner is readable, upgrade to a given scale
_ocr = None


def get_ocr():
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR()
    return _ocr


def ocr_text(img, scale=3):
    engine = get_ocr()
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    res, _ = engine(big)
    return " ".join(r[1] for r in (res or []))


def parse_depth_mm(text):
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(cm|mm)", text)
    if not m:
        return np.nan
    v = float(m.group(1).replace(",", "."))
    return v * 10 if m.group(2) == "cm" else v


def tick_positions(profile, min_gap=12, max_width=6):
    p = profile.astype(np.float32)
    on = p > max(p.max() * 0.5, 40)
    pos, i = [], 0
    while i < len(p):
        if on[i]:
            j = i
            while j < len(p) and on[j]:
                j += 1
            if j - i <= max_width:
                pos.append((i + j - 1) / 2)
            i = j
        else:
            i += 1
    keep = []
    for q in pos:
        if not keep or q - keep[-1] >= min_gap:
            keep.append(q)
    return np.array(keep)


def regular_train(pos, tol=0.06, max_skip=3):
    if len(pos) < 3:
        return np.nan, 0, np.nan, np.nan
    best, key = (np.nan, 0, np.nan, np.nan), (0, 0)
    for i in range(len(pos) - 1):
        s = pos[i + 1] - pos[i]
        for k in range(1, max_skip + 1):
            sk = s / k
            steps, last, hits = k, pos[i + 1], 2
            for q in pos[i + 2:]:
                m = round((q - last) / sk)
                if 1 <= m <= max_skip and abs(q - last - m * sk) < tol * sk * m:
                    steps += m; last = q; hits += 1
                elif q - last > max_skip * sk * 1.5:
                    break
            if k > 1 and hits < 4:  # 3 ticks cannot tell a spacing from half of it
                continue
            if hits >= 3 and hits >= 0.6 * (steps + 1) and (steps, hits) > key:
                best, key = ((last - pos[i]) / steps, steps, pos[i], last), (steps, hits)
    return best


def best_ruler(gray, axis, band, span):
    best = (np.nan, 0, np.nan, np.nan)
    lo, hi = span
    for k in range(*band):
        prof = gray[lo:hi, k] if axis == "y" else gray[k, lo:hi]
        t = regular_train(tick_positions(prof))
        if t[1] > best[1]:
            best = (t[0], t[1], t[2] + lo, t[3] + lo)
    return best


def layout(gray):
    h, w = gray.shape
    if (w, h) in ((1088, 644), (1200, 800)):
        if w == 1200 and gray[:30].mean() < 2:  # Lumify phone screenshots have a black top strip
            return "lumify"
        side = np.median(gray[100:h - 20, 90:140])
        return "telemed" if 35 < side < 80 else "siemens"
    return "crop"


def lumify_icon_ratio(gray):
    colmean = gray[150:600].astype(float).mean(0)
    x0 = int(np.argmax(colmean[200:700] > 25)) + 200
    roi = gray[60:250, max(x0 - 90, 0):x0 - 3]
    n, lab, st, _ = cv2.connectedComponentsWithStats((roi > 20).astype(np.uint8))
    if n < 2:
        return np.nan
    i = 1 + np.argmax(st[1:, 4])
    cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    _, (a, b), ang = cv2.fitEllipse(cs[0])
    wa, ha = (a, b) if (ang < 45 or ang > 135) else (b, a)
    return wa / ha


def measure_scale(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot read image {path}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    lay = layout(gray)
    r = dict(image_id=path.name, layout=lay, w=w, h=h, sx=np.nan, sy=np.nan, aspect=np.nan,
             depth_mm=np.nan, tick_mm=np.nan, ny=0, nx=0, span=np.nan, ocr="", depth_src="ocr")
    if lay == "siemens":
        r["ocr"] = ocr_text(bgr[90:h - 60, 960:1100])
        _, n, a, b = best_ruler(gray, "y", (w - 80, w), (40, h - 40))
        r.update(depth_mm=parse_depth_mm(r["ocr"]), ny=n, span=b - a, aspect=SIEMENS_ASPECT)
    elif lay == "telemed":
        r["ocr"] = ocr_text(bgr[40:140, w - 110:w])
        r["depth_mm"] = parse_depth_mm(r["ocr"])
        band = (0, 20) if w == 1088 else (40, 110)
        s, n, _, _ = best_ruler(gray, "y", band, (0, h))
        r.update(sy=s / 10, ny=n, tick_mm=10.0)
        s, n, _, _ = best_ruler(gray, "x", (h - 12, h), (130, w - 130))
        r.update(sx=s / 10, nx=n)
        r["aspect"] = r["sx"] / r["sy"]
    elif lay == "crop":
        s, n, _, _ = best_ruler(gray, "x", (h - 8, h), (0, w))
        r.update(sx=s / 10, sy=s / 10, nx=n, tick_mm=10.0, aspect=1.0)
    else:  # lumify
        r["ocr"] = ocr_text(bgr[60:600, w - 120:w])
        _, n, a, b = best_ruler(gray, "y", (0, 30), (90, h - 40))
        r.update(depth_mm=parse_depth_mm(r["ocr"]), ny=n, span=b - a, aspect=lumify_icon_ratio(gray))
    return r


def measure_scales(files):
    """One row per file: layout, sx and sy in px/mm."""
    df = pd.DataFrame([measure_scale(p) for p in files])
    for lay in ("siemens", "lumify"):
        m = df.layout == lay
        key = lambda g: list(zip(g.ny, (g.span / 4).round()))
        ok = m & df.depth_mm.notna()
        lut = {}
        for k, d in zip(key(df[ok]), df.depth_mm[ok]):
            lut.setdefault(k, []).append(d)
        miss = m & df.depth_mm.isna()
        for i, k in zip(df.index[miss], key(df[miss])):
            vals = lut.get(k, [])
            if vals and len(set(vals)) == 1:
                df.loc[i, ["depth_mm", "depth_src"]] = vals[0], "lut"
        df.loc[m, "sy"] = df.span[m] / df.depth_mm[m]
        df.loc[m, "sx"] = df.sy[m] * df.aspect[m]
        df.loc[m, "tick_mm"] = df.depth_mm[m] / df.ny[m]

    crop = df.layout == "crop"
    grp = (df.h / 10).round()
    med = df[crop].groupby(grp[crop]).sx.median()
    for i in df.index[crop]:
        m = med[grp[i]]
        if not abs(df.sx[i] / m - 1) < 0.05:
            df.loc[i, ["sx", "sy"]] = m

    std = df.tick_mm.round(2).isin((2.0, 2.5, 5.0, 10.0))
    med = df[std].groupby(["layout", "depth_mm"])[["sx", "sy"]].median()
    for i in df.index[~std & df.depth_mm.notna()]:
        k = (df.layout[i], df.depth_mm[i])
        if k in med.index:
            df.loc[i, ["sx", "sy"]] = med.loc[k].values

    tm = df.layout == "telemed"
    med = df[tm].groupby(["w", "h"]).aspect.median()
    for i in df.index[tm]:
        m = med[(df.w[i], df.h[i])]
        if not abs(df.aspect[i] / m - 1) < 0.03:
            df.loc[i, "sx"] = df.sy[i] * m
            df.loc[i, "aspect"] = m

    bad = df[["sx", "sy"]].isna().any(axis=1)
    df["scale_src"] = np.where(bad, "fallback", "image")
    for i in df.index[bad]:
        same = df[~bad & (df.layout == df.layout[i])]
        for c in ("sx", "sy"):
            df.loc[i, c] = same[c].median() if len(same) else FALLBACK_PX_PER_MM
    return df
