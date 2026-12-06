# SPDX-License-Identifier: GPL-3.0-only
"""Probability maps to pennation angle, fascicle length and muscle thickness.

`measure` is the segment geometry of watehell and mawramusawwar, with our threshold cascade (Gate 3 runs).
`measure_dual` adds a pooled-covariance fascicle angle (Gate 4 run). All lengths are in mm.
"""
from dataclasses import dataclass

import cv2
import numpy as np

FALLBACK = dict(pa_deg=15.0, fl_mm=70.0, mt_mm=20.0)


@dataclass(frozen=True)
class Mode:
    thresholds: tuple  # tried in turn
    min_width: float  # smallest band, as a share of the map width
    min_rel_extent: float


MODES = {
    "prob_avg": Mode((0.50, 0.40, 0.32), 0.02, 0.30),
    "watehell": Mode((0.50,), 0.03, 0.35),
}


def _column_profile(mask_comp, prob, cols):
    ys, xs = np.nonzero(mask_comp)
    cy, top, bot = [], [], []
    for c in cols:
        yc = ys[xs == c]
        cy.append(np.average(yc, weights=prob[yc, c]))
        top.append(yc.min() - 0.5)
        bot.append(yc.max() + 0.5)
    return np.array(cy), np.array(top), np.array(bot)


def _apo_curves_single(p_apo, mx, my, thr=0.5, merge_mm=4.0, min_gap_mm=6.0, min_rel_extent=0.30, min_width=0.02,
                       min_rel_mass=0.0):
    """min_rel_mass > 0 drops bands with less probability mass than that share of the strongest one, before the
    gap check (code/offline_bench.py apo_bands, used for the Telemed host-aspect change)."""
    h, w = p_apo.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats((p_apo > thr).astype(np.uint8), connectivity=8)
    comps = []
    for i in range(1, n):
        if st[i, 2] < min_width * w: continue
        m = lab == i
        cols = np.unique(np.nonzero(m)[1])
        cy, top, bot = _column_profile(m, p_apo, cols)
        comps.append(dict(X=cols * mx, c=cy * my, top=top * my, bot=bot * my, mass=p_apo[m].sum() * mx * my))
    if not comps: return None
    xc = np.median(np.concatenate([c['X'] for c in comps]))
    depth = [np.polyval(np.polyfit(c['X'], c['c'], 1), xc) if len(c['X']) > 1 else c['c'].mean() for c in comps]
    bands = []
    for k in np.argsort(depth):
        if bands and depth[k] - bands[-1]['d'] < merge_mm:
            b = bands[-1]
            for key in ('X', 'c', 'top', 'bot'): b[key] = np.concatenate([b[key], comps[k][key]])
            b['mass'] += comps[k]['mass']
        else: bands.append(dict(d=depth[k], **comps[k]))
    ext = np.array([b['X'].max() - b['X'].min() for b in bands])
    bands = [b for b, e in zip(bands, ext) if e >= min_rel_extent * ext.max()]
    mmax = max(b['mass'] for b in bands)
    bands = [b for b in bands if b['mass'] >= min_rel_mass * mmax]
    out = []
    for b in bands:
        if out and b['d'] - out[-1]['d'] < min_gap_mm: continue
        deg = 2 if b['X'].max() - b['X'].min() > 15 else 1
        b['fit'] = {k: np.polyfit(b['X'], b[k], deg) for k in ('c', 'top', 'bot')}
        b['lo'], b['hi'] = b['X'].min(), b['X'].max()
        out.append(b)
        if len(out) == 2: break
    return out if len(out) == 2 else None


def apo_curves(p_apo, mx, my, mode, min_rel_mass=0.0):
    for t in mode.thresholds:
        res = _apo_curves_single(p_apo, mx, my, thr=t, min_rel_extent=mode.min_rel_extent, min_width=mode.min_width,
                                 min_rel_mass=min_rel_mass)
        if res is not None:
            return res
    return None


def _shared_span(sup, deep):
    lo, hi = max(sup['lo'], deep['lo']), min(sup['hi'], deep['hi'])
    if hi - lo < 3: lo, hi = min(sup['lo'], deep['lo']), max(sup['hi'], deep['hi'])
    return lo, hi


def centre_distance(sup, deep, n=50):
    lo, hi = _shared_span(sup, deep)
    pad = 0.1 * (hi - lo)
    Xd = np.linspace(lo + pad, hi - pad, n); Yd = np.polyval(deep['fit']['c'], Xd)
    Xs = np.linspace(lo - 0.5 * (hi - lo), hi + 0.5 * (hi - lo), 400); Ys = np.polyval(sup['fit']['c'], Xs)
    return float(np.sqrt((Xd[:, None] - Xs[None]) ** 2 + (Yd[:, None] - Ys[None]) ** 2).min(1).mean())


def muscle_thickness(sup, deep):
    th_sup = np.median(sup["bot"] - sup["top"])
    th_deep = np.median(deep["bot"] - deep["top"])
    return centre_distance(sup, deep) - (th_sup + th_deep) / 2.0


def _fascicle_segments_single(p_fasc, mx, my, thr=0.5, min_len_mm=4.0):
    n, lab, st, _ = cv2.connectedComponentsWithStats((p_fasc > thr).astype(np.uint8), connectivity=8)
    segs = []
    for i in range(1, n):
        if st[i, 4] < 6: continue
        ys, xs = np.nonzero(lab == i)
        P = np.stack([xs * mx, ys * my], 1); c = P.mean(0)
        _, s, vt = np.linalg.svd(P - c, full_matrices=False)
        proj = (P - c) @ vt[0]; L = proj.max() - proj.min()
        if L < min_len_mm or s[0] < 3 * (s[1] + 1e-6): continue
        ang = (np.degrees(np.arctan2(vt[0][1], vt[0][0])) + 90) % 180 - 90
        segs.append((c[0], c[1], ang, L))
    return segs


def fascicle_segments(p_fasc, mx, my, mode):
    segs = []
    for t in mode.thresholds:
        segs = _fascicle_segments_single(p_fasc, mx, my, thr=t)
        if len(segs) >= 2:
            return segs
    return segs


def _slope_deg(poly, X):
    return float(np.degrees(np.arctan(np.polyval(np.polyder(poly), X))))


def _intersect(cx, cy, ang, poly):
    k = np.tan(np.radians(ang))
    q = np.array(poly, dtype=float).copy(); q[-1] -= cy - k * cx; q[-2] -= k
    r = np.roots(q); r = r[np.isreal(r)].real
    if len(r) == 0: return None
    X = r[np.argmin(np.abs(r - cx))]
    return np.array([X, cy + k * (X - cx)])


def _wmedian(v, w):
    o = np.argsort(v); cw = np.cumsum(w[o])
    return float(v[o][np.searchsorted(cw, cw[-1] / 2)])


def pa_depth_fit(S, at=0.9, min_n=5):
    if len(S) < min_n or np.ptp(S[:, 0]) < 0.2: return None
    return float(np.polyval(np.polyfit(S[:, 0], S[:, 1], 1, w=np.sqrt(S[:, 2])), at))


def measure(p_apo, p_fasc, mx, my, mode, apo=None, fl_factor=0.9, pa_at=0.9):
    out = dict(FALLBACK, ok=False, segs=np.zeros((0, 4)), apo=None)
    if apo is None: apo = apo_curves(p_apo, mx, my, mode)
    if apo is None: return out
    sup, deep = apo
    out['apo'] = apo
    out['mt_mm'] = muscle_thickness(sup, deep)
    sup_line = sup['fit']['c']
    deep_line = deep['fit']['c']
    rows = []
    for cx, cy, ang, L in fascicle_segments(p_fasc, mx, my, mode):
        ys, yd = np.polyval(sup['fit']['c'], cx), np.polyval(deep['fit']['c'], cx)
        if not (ys - 2 < cy < yd + 2): continue
        pa = abs(((ang - _slope_deg(deep['fit']['c'], np.clip(cx, deep['lo'], deep['hi']))) + 90) % 180 - 90)
        if not (2 < pa < 60): continue
        p1, p2 = _intersect(cx, cy, ang, sup_line), _intersect(cx, cy, ang, deep_line)
        fl = np.linalg.norm(p1 - p2) if p1 is not None and p2 is not None else np.nan
        rows.append(((cy - ys) / max(yd - ys, 1e-6), pa, L, fl))
    if not rows: return out
    S = np.array(rows)
    out['segs'] = S; out['ok'] = True
    pa = pa_depth_fit(S, at=pa_at)
    out['pa_deg'] = pa if pa is not None else _wmedian(S[:, 1], S[:, 2])
    good = np.isfinite(S[:, 3]) & (S[:, 3] > 10) & (S[:, 3] < 300)
    fl_ext = _wmedian(S[good, 3], S[good, 2]) if good.any() else (out['mt_mm'] / np.sin(np.radians(max(out['pa_deg'], 3.0))))
    out['fl_mm'] = fl_ext * fl_factor
    return out


DEVICE_FALLBACKS = {
    'siemens': dict(pa_deg=16.5, fl_mm=88.0, mt_mm=22.5),
    'telemed': dict(pa_deg=15.5, fl_mm=80.0, mt_mm=20.5),
    'lumify': dict(pa_deg=18.0, fl_mm=60.0, mt_mm=17.0),
    'crop': dict(pa_deg=16.0, fl_mm=75.0, mt_mm=20.0),
    'default': dict(pa_deg=16.2, fl_mm=82.0, mt_mm=21.0),
}


def get_fallback(layout):
    return dict(DEVICE_FALLBACKS.get(layout, DEVICE_FALLBACKS['default']), ok=False, segs=np.zeros((0, 4)), apo=None)


def _dual_apo_single(p_apo, mx, my, thr=0.5, merge_mm=4.0, min_gap_mm=6.0, min_rel_extent=0.30):
    h, w = p_apo.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats((p_apo > thr).astype(np.uint8), connectivity=8)
    comps = []
    for i in range(1, n):
        if st[i, 2] * mx < 8.0: continue
        m = lab == i; cols = np.where(m.any(0))[0]
        if len(cols) < 5: continue
        cy, top, bot = _column_profile(m, p_apo, cols)
        comps.append(dict(X=cols * mx, c=cy * my, top=top * my, bot=bot * my))
    if len(comps) < 2: return None
    depth = np.array([c['c'].mean() for c in comps])
    order = np.argsort(depth)
    bands = []
    for k in order:
        if bands and depth[k] - bands[-1]['d'] < merge_mm:
            b = bands[-1]; b['d'] = (b['d'] + depth[k]) / 2
            for key in ('X', 'c', 'top', 'bot'): b[key] = np.concatenate([b[key], comps[k][key]])
        else: bands.append(dict(d=depth[k], **comps[k]))
    ext = np.array([b['X'].max() - b['X'].min() for b in bands])
    bands = [b for b, e in zip(bands, ext) if e >= min_rel_extent * ext.max()]
    out = []
    for b in bands:
        if out and b['d'] - out[-1]['d'] < min_gap_mm: continue
        deg = 2 if b['X'].max() - b['X'].min() > 15 else 1
        b['fit'] = {k: np.polyfit(b['X'], b[k], deg) for k in ('c', 'top', 'bot')}
        b['lo'], b['hi'] = b['X'].min(), b['X'].max()
        out.append(b)
        if len(out) == 2: break
    return out if len(out) == 2 else None


def dual_apo_curves(p_apo, mx, my, thresholds=(0.50, 0.40, 0.32)):
    for thr in thresholds:
        res = _dual_apo_single(p_apo, mx, my, thr=thr)
        if res is not None: return res
    return None


def dual_thickness(sup, deep, xs_rel=(0.2, 0.5, 0.8)):
    lo, hi = _shared_span(sup, deep)
    X = lo + np.array(xs_rel) * (hi - lo)
    th_sup = np.median(sup["bot"] - sup["top"])
    th_deep = np.median(deep["bot"] - deep["top"])
    d = np.polyval(deep["fit"]["c"], X) - np.polyval(sup["fit"]["c"], X) - (th_sup + th_deep) / 2
    return float(np.mean(d))


def dual_segments(p_fasc, mx, my, thr=0.5, min_len_mm=4.0):
    n, lab, st, _ = cv2.connectedComponentsWithStats((p_fasc > thr).astype(np.uint8), connectivity=8)
    segs = []
    for i in range(1, n):
        if st[i, 4] < 6: continue
        ys, xs = np.nonzero(lab == i)
        P = np.stack([xs * mx, ys * my], 1); c = P.mean(0)
        _, s, vt = np.linalg.svd(P - c, full_matrices=False)
        proj = (P - c) @ vt[0]; L = proj.max() - proj.min()
        if L < min_len_mm or s[0] < 3 * (s[1] + 1e-6): continue
        ang = (np.degrees(np.arctan2(vt[0][1], vt[0][0])) + 90) % 180 - 90
        # Linearity score s0 / (s1 + eps)
        lin_score = float(s[0] / (s[1] + 1e-6))
        segs.append((c[0], c[1], ang, L, lin_score))
    return segs


def _measure_local(p_apo, p_fasc, mx, my, layout='default', apo=None, fl_factor=0.92):
    out = get_fallback(layout)
    if apo is None: apo = dual_apo_curves(p_apo, mx, my)
    if apo is None: return out
    sup, deep = apo
    out['apo'] = apo
    out['mt_mm'] = dual_thickness(sup, deep)
    sup_line, deep_line = sup['fit']['bot'], deep['fit']['top']
    rows = []
    for cx, cy, ang, L, lin in dual_segments(p_fasc, mx, my):
        ys, yd = np.polyval(sup['fit']['c'], cx), np.polyval(deep['fit']['c'], cx)
        if not (ys - 2 < cy < yd + 2): continue
        deep_slope = _slope_deg(deep['fit']['c'], np.clip(cx, deep['lo'], deep['hi']))
        pa = abs(((ang - deep_slope) + 90) % 180 - 90)
        if not (2 < pa < 60): continue
        p1, p2 = _intersect(cx, cy, ang, sup_line), _intersect(cx, cy, ang, deep_line)
        fl = np.linalg.norm(p1 - p2) if p1 is not None and p2 is not None else np.nan
        # Store: rel_depth, pa, length, fl, deep_slope
        rows.append(((cy - ys) / max(yd - ys, 1e-6), pa, L, fl, deep_slope))
    if not rows: return out
    S = np.array(rows)
    out['segs'] = S[:, :4]; out['ok'] = True
    pa = pa_depth_fit(S[:, :4], at=0.9)
    out['pa_deg'] = pa if pa is not None else _wmedian(S[:, 1], S[:, 2])
    
    # Tilt-Corrected Trigonometric Regularization
    deep_slope_avg = float(np.median(S[:, 4]))
    theta_fasc_abs = np.clip(out['pa_deg'] + deep_slope_avg, 4.0, 60.0)
    fl_trig = out['mt_mm'] / np.sin(np.radians(theta_fasc_abs))
    
    good = np.isfinite(S[:, 3]) & (S[:, 3] > 10) & (S[:, 3] < 300)
    fl_ext = _wmedian(S[good, 3], S[good, 2]) if good.any() else fl_trig
    # Blend 80% direct inner-border intersection with 20% tilt-corrected trig
    fl_blended = 0.80 * fl_ext + 0.20 * fl_trig
    out['fl_mm'] = fl_blended * fl_factor
    return out


def _measure_pooled(p_apo, p_fasc, mx, my, layout='default', apo=None, fl_factor=0.92):
    out = get_fallback(layout)
    if apo is None: apo = dual_apo_curves(p_apo, mx, my)
    if apo is None: return out
    sup, deep = apo
    out['apo'] = apo
    out['mt_mm'] = dual_thickness(sup, deep)
    h, w = p_fasc.shape
    
    # Mask muscle belly between aponeuroses
    xs = np.arange(w) * mx
    ys_sup = np.polyval(sup['fit']['c'], xs) / my
    ys_deep = np.polyval(deep['fit']['c'], xs) / my
    yy = np.arange(h)[:, None]
    between = (yy > ys_sup[None, :]) & (yy < ys_deep[None, :])
    clean_mask = (p_fasc > 0.40) & between
    
    n, lab, st, _ = cv2.connectedComponentsWithStats(clean_mask.astype(np.uint8), connectivity=8)
    C_pool = np.zeros((2, 2), dtype=float)
    total_pts = 0
    for i in range(1, n):
        if st[i, 4] < 8: continue
        y_pts, x_pts = np.nonzero(lab == i)
        P = np.column_stack([(x_pts - x_pts.mean()) * mx, (y_pts - y_pts.mean()) * my])
        C_pool += P.T @ P
        total_pts += len(P)
    if total_pts < 30:
        return out
    vals, vecs = np.linalg.eigh(C_pool)
    vx, vy = vecs[:, 1]
    if vx < 0: vx, vy = -vx, -vy
    ang_global = (np.degrees(np.arctan2(vy, vx)) + 90) % 180 - 90
    
    # Intersection of central belly ray with aponeuroses
    lo, hi = _shared_span(sup, deep)
    cx_mid = (lo + hi) / 2.0
    cy_mid = (np.polyval(sup['fit']['c'], cx_mid) + np.polyval(deep['fit']['c'], cx_mid)) / 2.0
    deep_slope = _slope_deg(deep['fit']['c'], cx_mid)
    out['pa_deg'] = abs(((ang_global - deep_slope) + 90) % 180 - 90)
    
    p1 = _intersect(cx_mid, cy_mid, ang_global, sup['fit']['bot'])
    p2 = _intersect(cx_mid, cy_mid, ang_global, deep['fit']['top'])
    if p1 is not None and p2 is not None:
        out['fl_mm'] = float(np.linalg.norm(p1 - p2)) * fl_factor
        out['ok'] = True
    else:
        theta_fasc = np.clip(out['pa_deg'] + deep_slope, 4.0, 60.0)
        out['fl_mm'] = (out['mt_mm'] / np.sin(np.radians(theta_fasc))) * fl_factor
        out['ok'] = True
    return out


def measure_dual(p_apo, p_fasc, mx, my, layout='default', apo=None, fl_factor=0.92):
    m_loc = _measure_local(p_apo, p_fasc, mx, my, layout=layout, apo=apo, fl_factor=fl_factor)
    m_glob = _measure_pooled(p_apo, p_fasc, mx, my, layout=layout, apo=m_loc.get('apo'), fl_factor=fl_factor)
    out = dict(m_loc)
    if m_loc.get('ok') and m_glob.get('ok'):
        # 65% Local SVD tracking + 35% Global pooled PCA (the winning variance-reduction ratio)
        out['pa_deg'] = 0.65 * m_loc['pa_deg'] + 0.35 * m_glob['pa_deg']
        out['fl_mm'] = 0.65 * m_loc['fl_mm'] + 0.35 * m_glob['fl_mm']
        out['mt_mm'] = 0.65 * m_loc['mt_mm'] + 0.35 * m_glob['mt_mm']
    elif m_glob.get('ok') and not m_loc.get('ok'):
        out['pa_deg'] = m_glob['pa_deg']
        out['fl_mm'] = m_glob['fl_mm']
        out['mt_mm'] = m_glob['mt_mm']
        out['ok'] = True
    return out


def texture_angle(gray, sx, sy, apo, r=4.0, depth_lo=0.45, depth_hi=0.92, margin_mm=1.0,
                  angles=np.arange(-50, 50.5, 0.5), min_abs=4.0):
    sup, deep = apo
    H0, W0 = gray.shape
    iso = cv2.resize(gray, (max(int(W0 * r / sx), 8), max(int(H0 * r / sy), 8)), interpolation=cv2.INTER_AREA).astype(np.float32)
    hp = iso - cv2.GaussianBlur(iso, (0, 0), 2.0 * r)
    h, w = hp.shape
    X = (np.arange(w) + 0.5) / r
    lo, hi = max(sup["lo"], deep["lo"]), min(sup["hi"], deep["hi"])
    ytop = np.polyval(sup["fit"]["bot"], X) + margin_mm
    ybot = np.polyval(deep["fit"]["top"], X) - margin_mm
    y0, y1 = ytop + depth_lo * (ybot - ytop), ytop + depth_hi * (ybot - ytop)
    Y = (np.arange(h)[:, None] + 0.5) / r
    roi = (Y >= y0[None]) & (Y <= y1[None]) & (X[None] >= lo) & (X[None] <= hi) & (ybot > ytop)[None]
    if roi.sum() < 400:
        return np.nan, np.nan
    yy, xx = np.nonzero(roi)
    v = hp[yy, xx]; v = (v - v.mean()) / (v.std() + 1e-6)
    best, best_a = -1, np.nan
    for a in angles:
        if abs(a) < min_abs:
            continue
        t = np.radians(a)
        b = np.round(-xx * np.sin(t) + yy * np.cos(t)).astype(np.int64); b -= b.min()
        n = np.bincount(b); s = np.bincount(b, weights=v)
        ok = n >= 15
        if ok.sum() < 5:
            continue
        score = float(np.average((s[ok] / n[ok]) ** 2, weights=n[ok]))
        if score > best:
            best, best_a = score, a
    if not np.isfinite(best_a):
        return np.nan, np.nan
    xc = np.clip((lo + hi) / 2, deep["lo"], deep["hi"])
    pa = abs(((best_a - _slope_deg(deep["fit"]["c"], xc)) + 90) % 180 - 90)
    return float(best_a), float(pa)
