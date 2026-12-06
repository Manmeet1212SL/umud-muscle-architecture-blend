# SPDX-License-Identifier: GPL-3.0-only
"""Mawra Musawar's "LB 0.306" table, rebuilt from public networks: texture-angle blend, depth-fitted PA, MT/sin(PA) term.

Run twice, once on watehell's pair (`ref`, as in `members.mawra`) and once on prvsiyan's public 5-fold ensemble
(maps rounded to 1/255); the two tables are averaged. The notebook's private 5-fold half is not public; prvsiyan's
public ensemble stands in for it.
"""
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd


COLS = ["pa_deg", "fl_mm", "mt_mm"]
RANGES = {"pa_deg": (5.0, 45.0), "fl_mm": (30.0, 200.0), "mt_mm": (10.0, 50.0)}
FALLBACK = {"pa_deg": 15.0, "fl_mm": 70.0, "mt_mm": 20.0}
SIEMENS_ASPECT = (1200.0 / 1152.0) / (800.0 / 864.0)
FALLBACK_PX_PER_MM = 13.5


def _column_profile(mask_comp: np.ndarray, prob: np.ndarray, cols: np.ndarray):
    ys, xs = np.nonzero(mask_comp)
    cy, top, bot = [], [], []
    for c in cols:
        yc = ys[xs == c]
        cy.append(np.average(yc, weights=prob[yc, c]))
        top.append(yc.min() - 0.5)
        bot.append(yc.max() + 0.5)
    return np.array(cy), np.array(top), np.array(bot)


def aponeuroses(
    p_apo: np.ndarray,
    mx: float,
    my: float,
    thr: float = 0.5,
    merge_mm: float = 4.0,
    min_gap_mm: float = 6.0,
    min_rel_extent: float = 0.35,
):
    _, w = p_apo.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats((p_apo > thr).astype(np.uint8), connectivity=8)
    comps = []
    for i in range(1, n):
        if st[i, 2] < 0.03 * w:
            continue
        m = lab == i
        cols = np.unique(np.nonzero(m)[1])
        cy, top, bot = _column_profile(m, p_apo, cols)
        comps.append(dict(X=cols * mx, c=cy * my, top=top * my, bot=bot * my))
    if not comps:
        return None
    xc = float(np.median(np.concatenate([c["X"] for c in comps])))
    depth = [
        float(np.polyval(np.polyfit(c["X"], c["c"], 1), xc)) if len(c["X"]) > 1 else float(c["c"].mean())
        for c in comps
    ]
    bands = []
    for k in np.argsort(depth):
        if bands and depth[k] - bands[-1]["d"] < merge_mm:
            b = bands[-1]
            for key in ("X", "c", "top", "bot"):
                b[key] = np.concatenate([b[key], comps[k][key]])
        else:
            bands.append(dict(d=depth[k], **comps[k]))
    ext = np.array([b["X"].max() - b["X"].min() for b in bands])
    bands = [b for b, e in zip(bands, ext) if e >= min_rel_extent * ext.max()]
    out = []
    for b in bands:
        if out and b["d"] - out[-1]["d"] < min_gap_mm:
            continue
        deg = 2 if b["X"].max() - b["X"].min() > 15.0 else 1
        b["fit"] = {k: np.polyfit(b["X"], b[k], deg) for k in ("c", "top", "bot")}
        b["lo"], b["hi"] = float(b["X"].min()), float(b["X"].max())
        out.append(b)
        if len(out) == 2:
            break
    return out if len(out) == 2 else None


def _shared_span(sup: dict, deep: dict) -> Tuple[float, float]:
    lo, hi = max(sup["lo"], deep["lo"]), min(sup["hi"], deep["hi"])
    if hi - lo < 3.0:
        lo, hi = min(sup["lo"], deep["lo"]), max(sup["hi"], deep["hi"])
    return lo, hi


def muscle_thickness_centre_minus_half(
    sup: dict, deep: dict, xs_rel: Tuple[float, ...] = (0.2, 0.5, 0.8)
) -> float:
    lo, hi = _shared_span(sup, deep)
    xs = lo + np.array(xs_rel) * (hi - lo)
    th = lambda b: float(np.median(b["bot"] - b["top"]))
    d = np.polyval(deep["fit"]["c"], xs) - np.polyval(sup["fit"]["c"], xs) - (th(sup) + th(deep)) / 2.0
    return float(np.mean(d))


def fascicle_segments(p_fasc: np.ndarray, mx: float, my: float, thr: float = 0.5, min_len_mm: float = 4.0):
    n, lab, st, _ = cv2.connectedComponentsWithStats((p_fasc > thr).astype(np.uint8), connectivity=8)
    segs = []
    for i in range(1, n):
        if st[i, 4] < 6:
            continue
        ys, xs = np.nonzero(lab == i)
        pts = np.stack([xs * mx, ys * my], 1)
        c = pts.mean(0)
        _, s, vt = np.linalg.svd(pts - c, full_matrices=False)
        proj = (pts - c) @ vt[0]
        length = float(proj.max() - proj.min())
        if length < min_len_mm or s[0] < 3.0 * (s[1] + 1e-6):
            continue
        ang = float((np.degrees(np.arctan2(vt[0][1], vt[0][0])) + 90.0) % 180.0 - 90.0)
        segs.append((float(c[0]), float(c[1]), ang, length))
    return segs


def _slope_deg(poly: np.ndarray, x: float) -> float:
    return float(np.degrees(np.arctan(np.polyval(np.polyder(poly), x))))


def _intersect(cx: float, cy: float, ang: float, poly: np.ndarray) -> Optional[np.ndarray]:
    k = np.tan(np.radians(ang))
    q = np.array(poly, dtype=float).copy()
    q[-1] -= cy - k * cx
    q[-2] -= k
    r = np.roots(q)
    r = r[np.isreal(r)].real
    if len(r) == 0:
        return None
    x = float(r[np.argmin(np.abs(r - cx))])
    return np.array([x, cy + k * (x - cx)])


def _wmedian(v: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][np.searchsorted(cw, cw[-1] / 2.0)])


def pa_depth_fit(S: np.ndarray, at: float = 0.9, min_n: int = 5) -> Optional[float]:
    if len(S) < min_n or np.ptp(S[:, 0]) < 0.2:
        return None
    return float(np.polyval(np.polyfit(S[:, 0], S[:, 1], 1, w=np.sqrt(S[:, 2])), at))


def measure_image_mawra(p_apo: np.ndarray, p_fasc: np.ndarray, mx: float, my: float) -> dict:
    out = dict(FALLBACK, ok=False, segs=np.zeros((0, 4)), apo=None)
    apo = aponeuroses(p_apo, mx, my, thr=0.5)
    if apo is None:
        return out
    sup, deep = apo
    out["apo"] = apo
    out["mt_mm"] = muscle_thickness_centre_minus_half(sup, deep)
    sup_line, deep_line = sup["fit"]["c"], deep["fit"]["c"]

    rows = []
    for cx, cy, ang, length in fascicle_segments(p_fasc, mx, my, thr=0.5):
        ys = float(np.polyval(sup["fit"]["c"], cx))
        yd = float(np.polyval(deep["fit"]["c"], cx))
        if not (ys - 2.0 < cy < yd + 2.0):
            continue
        pa = abs(((ang - _slope_deg(deep["fit"]["c"], float(np.clip(cx, deep["lo"], deep["hi"])))) + 90.0) % 180.0 - 90.0)
        if not (2.0 < pa < 60.0):
            continue
        p1, p2 = _intersect(cx, cy, ang, sup_line), _intersect(cx, cy, ang, deep_line)
        fl = float(np.linalg.norm(p1 - p2)) if p1 is not None and p2 is not None else float("nan")
        rows.append(((cy - ys) / max(yd - ys, 1e-6), pa, length, fl))
    if not rows:
        return out

    S = np.array(rows, dtype=float)
    out["segs"] = S
    out["ok"] = True
    pa_fit = pa_depth_fit(S, at=0.9)
    out["pa_deg"] = pa_fit if pa_fit is not None else _wmedian(S[:, 1], S[:, 2])
    fl_sin = out["mt_mm"] / np.sin(np.radians(max(out["pa_deg"], 3.0)))
    good = np.isfinite(S[:, 3]) & (S[:, 3] > 10.0) & (S[:, 3] < 300.0)
    fl_ext = _wmedian(S[good, 3], S[good, 2]) if good.any() else fl_sin
    out["fl_mm"] = fl_ext * 0.9
    return out


def texture_angle(
    gray: np.ndarray,
    sx: float,
    sy: float,
    apo,
    r: float = 4.0,
    depth_lo: float = 0.45,
    depth_hi: float = 0.92,
    margin_mm: float = 1.0,
    min_abs: float = 4.0,
) -> Tuple[float, float]:
    sup, deep = apo
    h0, w0 = gray.shape
    iso = cv2.resize(
        gray,
        (max(int(w0 * r / sx), 8), max(int(h0 * r / sy), 8)),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    hp = iso - cv2.GaussianBlur(iso, (0, 0), 2.0 * r)
    h, w = hp.shape
    xs_mm = (np.arange(w) + 0.5) / r
    lo, hi = max(sup["lo"], deep["lo"]), min(sup["hi"], deep["hi"])
    ytop = np.polyval(sup["fit"]["bot"], xs_mm) + margin_mm
    ybot = np.polyval(deep["fit"]["top"], xs_mm) - margin_mm
    y0 = ytop + depth_lo * (ybot - ytop)
    y1 = ytop + depth_hi * (ybot - ytop)
    ys_mm = (np.arange(h)[:, None] + 0.5) / r
    roi = (ys_mm >= y0[None]) & (ys_mm <= y1[None]) & (xs_mm[None] >= lo) & (xs_mm[None] <= hi) & (ybot > ytop)[None]
    if roi.sum() < 400:
        return float("nan"), float("nan")
    yy, xx = np.nonzero(roi)
    v = hp[yy, xx]
    v = (v - v.mean()) / (v.std() + 1e-6)
    best, best_a = -1.0, float("nan")
    for a in np.arange(-50.0, 50.5, 0.5):
        if abs(a) < min_abs:
            continue
        t = np.radians(a)
        b = np.round(-xx * np.sin(t) + yy * np.cos(t)).astype(np.int64)
        b -= b.min()
        n = np.bincount(b)
        s = np.bincount(b, weights=v)
        ok = n >= 15
        if ok.sum() < 5:
            continue
        mu = s[ok] / n[ok]
        score = float(np.average(mu ** 2, weights=n[ok]))
        if score > best:
            best, best_a = score, float(a)
    if not np.isfinite(best_a):
        return float("nan"), float("nan")
    xc = float(np.clip((lo + hi) / 2.0, deep["lo"], deep["hi"]))
    pa = abs(((best_a - _slope_deg(deep["fit"]["c"], xc)) + 90.0) % 180.0 - 90.0)
    return float(best_a), float(pa)


def build_single_set(
    maps: Dict[str, Tuple[np.ndarray, np.ndarray]],
    sc: pd.DataFrame,
    grays: Dict[str, np.ndarray],
    names_ordered: List[str],
    runs_arr: np.ndarray,
    tex_w: float = 0.5,
    fl_sin_w: float = 0.25,
) -> pd.DataFrame:
    rows, segs = [], []
    for name in names_ordered:
        pa_map, pf_map = maps[name]
        g = grays[name]
        h0, w0 = g.shape
        h, w = pa_map.shape
        sx = float(sc.loc[name, "sx"])
        sy = float(sc.loc[name, "sy"])
        mx, my = (w0 / float(w)) / sx, (h0 / float(h)) / sy
        m = measure_image_mawra(pa_map, pf_map, mx=mx, my=my)
        segs.append(m.pop("segs"))
        apo = m.pop("apo", None)
        m["pa_tex"] = texture_angle(g, sx, sy, apo)[1] if apo is not None else float("nan")
        rows.append(dict(image_id=name, layout=sc.loc[name, "layout"], **m))

    df = pd.DataFrame(rows)
    df["run"] = runs_arr
    for _, idx in df.groupby("run").groups.items():
        s_run = np.concatenate([segs[i] for i in idx])
        v = pa_depth_fit(s_run, at=0.9) if len(s_run) else None
        if v is not None:
            df.loc[idx, "pa_deg"] = v

    tex = df.groupby("run").pa_tex.transform("median")
    df["pa_deg"] = np.where(tex.notna(), (1.0 - tex_w) * df.pa_deg + tex_w * tex, df.pa_deg)
    fl_sin = df.mt_mm / np.sin(np.radians(df.pa_deg.clip(5.0, 45.0)))
    df["fl_mm"] = (1.0 - fl_sin_w) * df.fl_mm + fl_sin_w * fl_sin

    for c, (lo, hi) in RANGES.items():
        df[c] = df[c].clip(lo, hi)
    return df[["image_id", "layout", "ok"] + COLS].sort_values("image_id").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Evaluation & CLI
# ---------------------------------------------------------------------------



def member(files, grays, scale, run, ref_maps, ens_maps):
    """Common order of files, grays (list), scale (frame with sx, sy, layout), run ids; maps as (apo, fasc) lists."""
    names = [p.name for p in files]
    sc = scale.set_index("image_id").loc[names]
    gd = dict(zip(names, grays))
    q = lambda maps: {n: (np.round(a * 255.0) / 255.0, np.round(f * 255.0) / 255.0) for n, (a, f) in zip(names, maps)}
    a = build_single_set(dict(zip(names, ref_maps)), sc, gd, names, np.asarray(run))
    b = build_single_set(q(ens_maps), sc, gd, names, np.asarray(run))
    out = a[["image_id"]].copy()
    for c in COLS:
        out[c] = (0.5 * (a[c] + b[c])).round(3).clip(*RANGES[c])
    return out.set_index("image_id").loc[names].reset_index()  # the order of `files`, as the other members
