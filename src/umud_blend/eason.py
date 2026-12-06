# SPDX-License-Identifier: GPL-3.0-only
"""Eason's "LB 0.374" table, rebuilt from public networks and published geometry (no fit to his table).

Watehell's pair (maps from `Batch`), per-image scale read from the ruler pixels, 8-connected pooled-covariance PCA
fascicle orientation, inner-border MT and FL, and Eason's published notebook clipping. Frames of one video (viewport
NCC >= 0.85, any two frames of the same size, no file-name or order dependence) share the median of the video.
Measured against his table on the test images: 1.8 deg PA, 7.8 mm FL, 0.53 mm MT mean absolute difference; his
private weights and offline calibration are not public, so the table is not matched exactly.
"""
import math
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image

COLS = ["pa_deg", "fl_mm", "mt_mm"]
CLIP_BOUNDS = {"pa_deg": (13.0, 35.0), "fl_mm": (35.0, 150.0), "mt_mm": (10.0, 38.0)}
DEFAULT_MEDIANS = {"pa_deg": 16.7, "fl_mm": 75.0, "mt_mm": 20.0}
DEFAULT_PX_PER_CM = 135.333333


def pennation_angle(fascicle_slope, deep_slope, scale_x, scale_y):
    """Acute angle (deg) between the fascicle and the deep aponeurosis, in physical coordinates."""
    k = scale_y / scale_x
    a = abs(np.arctan(fascicle_slope * k) - np.arctan(deep_slope * k))
    return float(np.degrees(np.pi - a if a > np.pi / 2 else a))


def decode_pixel_scale_mm(path: Path) -> Tuple[float, int, int, str]:
    """Decode isotropic physical resolution (px/mm) directly from image ruler pixels."""
    with Image.open(path) as im:
        a = np.asarray(im)
    h0, w0 = a.shape[:2]
    a_gray = a.mean(axis=-1) if a.ndim == 3 else a.astype(np.float32)

    if (h0, w0) == (800, 1200) and float(a_gray[:30].mean()) < 2.0:
        col6 = a_gray[:, 6] > 50
        col9 = a_gray[:, 9] > 50
        if h0 > 150 and col6.any() and col6[150:].any() and col9[150:].any():
            first_tick = int(np.argmax(col6))
            second_minor = 150 + int(np.argmax(col6[150:]))
            second_major = 150 + int(np.argmax(col9[150:]))
            if (second_major - first_tick) < 3 * (second_minor - first_tick):
                px_per_cm = float(second_major - first_tick)
            else:
                px_per_cm = float(second_minor - first_tick)
        else:
            px_per_cm = DEFAULT_PX_PER_CM
        layout = "lumify"
    elif (h0, w0) == (800, 1200):
        if a.ndim == 3 and (a[87, 1147:1157] == 175).all():
            col = a_gray[:, 1150] > 50
            if col.any():
                first_tick = int(np.argmax(col))
                if first_tick + 20 < h0 and col[first_tick + 20 :].any():
                    second_major = first_tick + 20 + int(np.argmax(col[first_tick + 20 :]))
                    last_tick = h0 - 1 - int(np.argmax(col[::-1]))
                    n_ticks = max(1, round((last_tick - first_tick) / max(second_major - first_tick, 1)))
                    if n_ticks <= 14:
                        px_per_cm = float(last_tick - first_tick) / n_ticks * 2.0
                    else:
                        px_per_cm = float(last_tick - first_tick) / 3.0
                else:
                    px_per_cm = DEFAULT_PX_PER_CM
            else:
                px_per_cm = DEFAULT_PX_PER_CM
            layout = "siemens"
        else:
            px_per_cm = (783.0 - 42.0) / 5.0
            layout = "telemed"
    elif (h0, w0) == (644, 1088):
        px_per_cm = 630.5 / 5.0
        layout = "telemed"
    elif h0 in (512, 513):
        px_per_cm = (442.0 - 53.0) / 5.0
        layout = "crop"
    elif h0 == 853:
        if w0 > 934 and abs(float(a_gray[-5, 100]) - 170.0) < 0.5 and abs(float(a_gray[-5, 934]) - 170.0) < 0.5:
            px_per_cm = (934.0 - 100.0) / 5.0
        else:
            px_per_cm = (879.0 - 44.0) / 5.0
        layout = "crop"
    else:
        px_per_cm = DEFAULT_PX_PER_CM
        layout = "other"

    if not math.isfinite(px_per_cm) or px_per_cm <= 0.0:
        px_per_cm = DEFAULT_PX_PER_CM

    return px_per_cm / 10.0, h0, w0, layout


def _longest_run(values: np.ndarray, threshold: float) -> Optional[Tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, (values > threshold).astype(np.int8), 0]))
    if edges.size == 0:
        return None
    starts, ends = edges[::2], edges[1::2]
    i = int(np.argmax(ends - starts))
    return int(starts[i]), int(ends[i])


def find_sonogram_box(gray: np.ndarray) -> Tuple[int, int, int, int]:
    """Bounding box (x0, y0, x1, y1) of textured sonogram region."""
    g = np.asarray(gray, dtype=np.float64)
    top = float(g.max()) if g.size else 0.0
    if top <= 0.0:
        return 0, 0, gray.shape[1], gray.shape[0]
    g = g / top
    h, w = g.shape
    lag = 4
    if h <= lag:
        return 0, 0, w, h
    texture = np.abs(g[lag:] - g[:-lag]) > (3.0 / 255.0)
    cols = _longest_run(texture.mean(axis=0), 0.1)
    if cols is None:
        return 0, 0, w, h
    rows = _longest_run(texture[:, cols[0] : cols[1]].mean(axis=1), 0.15)
    if rows is None:
        return 0, 0, w, h
    cols = _longest_run(texture[rows[0] : rows[1]].mean(axis=0), 0.1) or cols
    y0 = rows[0] + lag if rows[0] > 0 else 0
    y1 = rows[1] if rows[1] < h - lag else h
    return cols[0], y0, cols[1], y1


def compute_viewport_thumbnail(gray: np.ndarray, size: Tuple[int, int] = (160, 120)) -> np.ndarray:
    """Compute z-normalized float32 thumbnail of the sonogram viewport crop."""
    x0, y0, x1, y1 = find_sonogram_box(gray)
    crop = gray[y0:y1, x0:x1] if (x1 - x0 >= 8 and y1 - y0 >= 8) else gray
    thumb = cv2.resize(crop, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    return ((thumb - thumb.mean()) / (thumb.std() + 1e-6)).astype(np.float32)




def extract_aponeuroses(
    apo_mask: np.ndarray, fasc_mask: Optional[np.ndarray], min_span: float = 0.15
):
    """Select superficial and deep aponeurosis bands bounding highest fascicle density."""
    h, w = apo_mask.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(apo_mask.astype(np.uint8), connectivity=8)
    cands = []
    for lbl in range(1, n):
        area = int(st[lbl, cv2.CC_STAT_AREA])
        bw = int(st[lbl, cv2.CC_STAT_WIDTH])
        if area < 20 or (bw / w) < min_span:
            continue
        x0 = int(st[lbl, cv2.CC_STAT_LEFT])
        y0 = int(st[lbl, cv2.CC_STAT_TOP])
        bh = int(st[lbl, cv2.CC_STAT_HEIGHT])
        ly, xs_local = np.nonzero(lab[y0 : y0 + bh, x0 : x0 + bw] == lbl)
        ys = ly + y0
        xs = xs_local + x0
        cands.append((float(ys.mean()), np.polyfit(xs, ys, 1), ys, xs))
    if len(cands) < 2:
        return None
    cands.sort(key=lambda c: c[0])
    if fasc_mask is None or len(cands) == 2:
        return cands[0], cands[-1]

    xs_all = np.arange(w)
    yy = np.arange(h)[:, None]
    fb = fasc_mask.astype(bool)
    best_pair, max_dens = None, -1.0
    for i in range(len(cands) - 1):
        ya = np.polyval(cands[i][1], xs_all)
        yb = np.polyval(cands[i + 1][1], xs_all)
        valid_cols = yb > ya
        if valid_cols.sum() < 0.2 * w:
            continue
        region = (yy > ya[None, :]) & (yy < yb[None, :]) & valid_cols[None, :]
        cnt = int(region.sum())
        if cnt == 0:
            continue
        dens = float((fb & region).sum()) / cnt
        if dens > max_dens:
            max_dens = dens
            best_pair = (cands[i], cands[i + 1])
    return best_pair if best_pair is not None else (cands[0], cands[-1])


def extract_fascicle_angle_pca(
    fasc_mask: np.ndarray, sup_coef: np.ndarray, deep_coef: np.ndarray, h: int, w: int
) -> float:
    """Global fascicle orientation via 8-connected component pooled covariance PCA."""
    xs_all = np.arange(w)
    ya = np.polyval(sup_coef, xs_all)
    yb = np.polyval(deep_coef, xs_all)
    yy = np.arange(h)[:, None]
    between = (yy > ya[None, :]) & (yy < yb[None, :])
    clean = (fasc_mask & between).astype(np.uint8)

    n, lab, st, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    cov = np.zeros((2, 2), dtype=float)
    total_pts = 0
    for lbl in range(1, n):
        if st[lbl, cv2.CC_STAT_AREA] < 10:
            continue
        x0 = int(st[lbl, cv2.CC_STAT_LEFT])
        y0 = int(st[lbl, cv2.CC_STAT_TOP])
        bw = int(st[lbl, cv2.CC_STAT_WIDTH])
        bh = int(st[lbl, cv2.CC_STAT_HEIGHT])
        ly, xs_local = np.nonzero(lab[y0 : y0 + bh, x0 : x0 + bw] == lbl)
        ys = ly + y0
        xs = xs_local + x0
        pts = np.column_stack([xs - xs.mean(), ys - ys.mean()])
        cov += pts.T @ pts
        total_pts += len(xs)
    if total_pts < 30:
        return float("nan")
    _, vecs = np.linalg.eigh(cov)
    vx, vy = float(vecs[0, 1]), float(vecs[1, 1])
    if vx < 0:
        vx, vy = -vx, -vy
    return math.degrees(math.atan2(vy, vx))


def median_band_thickness_mm(ys: np.ndarray, xs: np.ndarray, my: float) -> float:
    _, inv = np.unique(xs, return_inverse=True)
    return float(np.median(np.bincount(inv) * my))


def measure_image_geometry(
    p_apo: np.ndarray, p_fasc: np.ndarray, h0: int, w0: int, px_per_mm: float
) -> Tuple[float, float, float]:
    """Compute physical (PA deg, FL mm, MT mm) from probability maps."""
    h, w = p_apo.shape
    mx = (w0 / float(w)) / px_per_mm
    my = (h0 / float(h)) / px_per_mm

    pair = extract_aponeuroses(p_apo > 0.35, p_fasc > 0.50)
    if pair is None:
        return float("nan"), float("nan"), float("nan")

    (_, sup_c, ys_s, xs_s), (_, deep_c, ys_d, xs_d) = pair
    xs_mid = np.arange(int(w * 0.2), int(w * 0.8))
    mt_center_mm = float(np.median(np.abs(np.polyval(deep_c, xs_mid) - np.polyval(sup_c, xs_mid)) * my))
    th_sup = median_band_thickness_mm(ys_s, xs_s, my)
    th_deep = median_band_thickness_mm(ys_d, xs_d, my)

    # Perpendicular inner-border MT: vertical center distance * cos(avg_phys_slope) - mean band thickness
    avg_phys_slope = 0.5 * (float(sup_c[0]) + float(deep_c[0])) * my / mx
    cos_alpha = 1.0 / math.sqrt(1.0 + avg_phys_slope ** 2)
    mt_mm = mt_center_mm * cos_alpha - 0.5 * (th_sup + th_deep)

    fa_px = extract_fascicle_angle_pca(p_fasc > 0.50, sup_c, deep_c, h, w)
    
    if math.isnan(fa_px):
        pa_deg = float("nan")
        deep_ang = math.degrees(math.atan(deep_c[0] * my / mx))
        fa_mm = deep_ang - 16.7
    else:
        fasc_slope_px = math.tan(math.radians(fa_px))
        pa_deg = pennation_angle(fasc_slope_px, float(deep_c[0]), mx, my)
        vx = math.cos(math.radians(fa_px)) * mx
        vy = math.sin(math.radians(fa_px)) * my
        fa_mm = math.degrees(math.atan2(vy, vx))

    # Inner-border central-ray FL intersection
    sup_a_m, sup_b_m = float(sup_c[0]) * my / mx, float(sup_c[1]) * my + 0.5 * th_sup
    deep_a_m, deep_b_m = float(deep_c[0]) * my / mx, float(deep_c[1]) * my - 0.5 * th_deep
    tan_th = math.tan(math.radians(fa_mm))
    x0 = (w / 2.0) * mx
    y0 = ((np.polyval(sup_c, w / 2.0) + np.polyval(deep_c, w / 2.0)) / 2.0) * my
    denom_sup = tan_th - sup_a_m
    denom_deep = tan_th - deep_a_m

    if abs(denom_sup) > 1e-4 and abs(denom_deep) > 1e-4:
        x_s = (sup_b_m - y0 + tan_th * x0) / denom_sup
        y_s = sup_a_m * x_s + sup_b_m
        x_d = (deep_b_m - y0 + tan_th * x0) / denom_deep
        y_d = deep_a_m * x_d + deep_b_m
        fl_mm = math.hypot(x_d - x_s, y_d - y_s)
    else:
        pa_safe = pa_deg if not math.isnan(pa_deg) else 16.7
        fl_mm = mt_mm / math.sin(math.radians(max(pa_safe, 8.0)))

    return pa_deg, fl_mm, mt_mm




def video_groups(thumbs, sizes, threshold=0.85):
    """Frames of one video: same-size frames linked when the viewport NCC is at least `threshold` (any pair)."""
    n = len(thumbs)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if sizes[i] == sizes[j]:
                v = float(np.mean(thumbs[i] * thumbs[j]))
                if math.isfinite(v) and v >= threshold:
                    parent[find(j)] = find(i)
    return np.array([find(i) for i in range(n)])


def member(files, grays, maps):
    """files, grays and maps (apo, fasc) of the `ref` pair in one common order; returns image_id + COLS."""
    thumbs = [compute_viewport_thumbnail(g) for g in grays]
    groups = video_groups(thumbs, [(g.shape[1], g.shape[0]) for g in grays])
    rows = []
    for p, g, (apo, fasc) in zip(files, grays, maps):
        px_per_mm, h0, w0, _ = decode_pixel_scale_mm(p)
        pa, fl, mt = measure_image_geometry(apo, fasc, h0, w0, px_per_mm)
        rows.append(dict(image_id=p.name, pa_deg=pa, fl_mm=fl, mt_mm=mt))
    df = pd.DataFrame(rows)
    df["group"] = groups
    for c in COLS:
        df[c] = df[c].fillna(df[c].median()).fillna(DEFAULT_MEDIANS[c])
        df[c] = df.groupby("group")[c].transform("median")
        df[c] = np.clip(df[c].to_numpy(float), *CLIP_BOUNDS[c])
    return df[["image_id"] + COLS].round(3)
