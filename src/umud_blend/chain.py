# SPDX-License-Identifier: GPL-3.0-only
"""Our half of the blend, in the order it was built for the submission (configs/blend.json, "chain").

gate4/gate3/gate2 -> consensus; three mixes of the consensus with the table blend ("quad"); Gate 5 with FL clamp;
per-image median of the four (candidate3); + N55 supported-depth change; global constants; host aspect on
stretched Telemed frames. No step depends on file names or input order.
Each step's weights are the ones in the commands that made the submitted files.
"""
import numpy as np
import pandas as pd

from .blend import COLS


def _t(df):
    return df.set_index("image_id").sort_index()[COLS]


def consensus(g4, g3, g2, w):
    return pd.DataFrame({c: sum(w[c][k] * x[c] for k, x in (("gate4", g4), ("gate3", g3), ("gate2", g2)))
                         for c in COLS}).round(3)


def mix(ours, quad, w):
    return pd.DataFrame({c: w[c] * ours[c] + (1 - w[c]) * quad[c] for c in COLS}).round(3)


def build(tabs, n55_delta, telemed, cfg):
    """tabs: member tables (image_id + COLS); n55_delta and telemed: tables image_id, pa_deg, fl_mm."""
    k = cfg["chain"]
    t = {n: _t(x) for n, x in tabs.items()}
    ids = t["gate3"].index
    if any(not x.index.equals(ids) for x in t.values()):
        raise ValueError("members cover different images")
    quad = sum(w * t[n] for n, w in k["quad"].items()) / sum(k["quad"].values())
    opt = consensus(t["gate4"], t["gate3"], t["gate2"], k["consensus"])
    ft, ap, v4 = (mix(opt, quad, k["mix"][n]) for n in ("fine_tuned", "asym_penta", "v4_sub25"))
    v4.loc[(opt.fl_mm - quad.fl_mm).abs() > k["v4_fl_clamp_mm"], "fl_mm"] = quad.fl_mm
    g5 = t["gate5"].copy()
    g5.loc[g5.fl_mm > k["gate5_fl_max_mm"], "fl_mm"] = opt.fl_mm
    c3 = pd.DataFrame({c: np.median(np.stack([ft[c], ap[c], v4[c], g5[c]]), 0) for c in COLS}, index=ids)

    nd = n55_delta.set_index("image_id").reindex(ids)
    # The submitted file then pulled PA and FL 25% toward the median of groups of consecutive similar rows in
    # file-name order. Removed: it depends on input order (rule 2.9.b) and moved the final file by 0.0009 metric units.
    m = c3.copy()
    m["pa_deg"] = (c3.pa_deg + nd.pa_deg).round(3).clip(5, 45)
    m["fl_mm"] = (c3.fl_mm + nd.fl_mm).round(3).clip(30, 140)

    c = cfg["constants"]
    tm = telemed.set_index("image_id").reindex(ids)
    m["pa_deg"] = m.pa_deg + c["pa_add_deg"] + tm.pa_deg
    m["fl_mm"] = m.fl_mm * c["fl_scale"] * tm.fl_mm
    m["mt_mm"] = m.mt_mm + c["mt_add_mm"]
    return m.reset_index()
