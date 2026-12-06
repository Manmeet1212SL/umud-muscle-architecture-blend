# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
import pandas as pd
import pytest
from umud_blend import blend, chain

C = ["pa_deg", "fl_mm", "mt_mm"]
NAMES = ("gate2", "gate3", "gate4", "gate5", "watehell", "eason", "mawra")


def _t(ids, pa, fl, mt):
    return pd.DataFrame(dict(image_id=ids, pa_deg=pa, fl_mm=fl, mt_mm=mt))


def _zero(ids, ratio=1.0):
    return pd.DataFrame(dict(image_id=ids, pa_deg=0.0, fl_mm=ratio))


def test_config_weights_are_convex():
    k = blend.load_config()["chain"]
    for c in C:
        assert sum(k["consensus"][c].values()) == pytest.approx(1.0)
        assert all(0 <= k["mix"][m][c] <= 1 for m in k["mix"])


def test_equal_members_give_the_constants_only():
    cfg = blend.load_config()
    ids = ["b", "a"]
    tabs = {n: _t(ids, 15.0, 80.0, 20.0) for n in NAMES}
    out = chain.build(tabs, _t(ids, 0.0, 0.0, 0.0)[["image_id", "pa_deg", "fl_mm"]], _zero(ids), cfg).set_index("image_id")
    k = cfg["constants"]
    assert out.pa_deg.tolist() == pytest.approx([15.0 + k["pa_add_deg"]] * 2)
    assert out.fl_mm.tolist() == pytest.approx([80.0 * k["fl_scale"]] * 2)
    assert out.mt_mm.tolist() == pytest.approx([20.0 + k["mt_add_mm"]] * 2)


def test_gate5_fl_above_the_limit_falls_back_and_the_median_ignores_one_outlier():
    cfg = blend.load_config()
    ids = ["a"]
    tabs = {n: _t(ids, 15.0, 80.0, 20.0) for n in NAMES}
    tabs["gate5"] = _t(ids, 40.0, 180.0, 20.0)  # FL above 120 mm -> consensus FL; PA outlier -> median of 4
    out = chain.build(tabs, _zero(ids, 0.0), _zero(ids), cfg)
    assert out.pa_deg[0] == pytest.approx(15.0 + cfg["constants"]["pa_add_deg"])
    assert out.fl_mm[0] == pytest.approx(80.0 * cfg["constants"]["fl_scale"])


def test_output_does_not_depend_on_input_order_or_names():
    cfg = blend.load_config()
    rng = np.random.default_rng(0)
    ids = [f"img{i}" for i in range(6)]
    tabs = {n: _t(ids, rng.uniform(10, 25, 6), rng.uniform(50, 110, 6), rng.uniform(15, 25, 6)) for n in NAMES}
    nd, tm = _zero(ids, 0.0), _zero(ids)
    a = chain.build(tabs, nd, tm, cfg).set_index("image_id")
    ren = {i: f"z{5 - k}" for k, i in enumerate(ids)}  # renamed so the sort order reverses
    p = rng.permutation(6)
    shuf = lambda df: df.iloc[p].assign(image_id=df.image_id.iloc[p].map(ren))
    b = chain.build({n: shuf(x) for n, x in tabs.items()}, shuf(nd), shuf(tm), cfg).set_index("image_id")
    b.index = b.index.map({v: k for k, v in ren.items()})
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())


def test_n55_change_is_added_before_the_constants():
    cfg = blend.load_config()
    ids = ["a"]
    tabs = {n: _t(ids, 15.0, 80.0, 20.0) for n in NAMES}
    nd = pd.DataFrame(dict(image_id=ids, pa_deg=[0.5], fl_mm=[-2.0]))
    out = chain.build(tabs, nd, _zero(ids), cfg)
    k = cfg["constants"]
    assert out.pa_deg[0] == pytest.approx(15.5 + k["pa_add_deg"])
    assert out.fl_mm[0] == pytest.approx(78.0 * k["fl_scale"])
