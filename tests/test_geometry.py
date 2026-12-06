# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
import pytest
from umud_blend import geometry as g


def _maps(pa_deg=15.0, mt_px=200, h=384, w=576, band=12):
    """Two horizontal bands and parallel fascicle dashes at a known angle (1 px = 0.1 mm)."""
    apo, fas = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    apo[60:60 + band], apo[60 + mt_px:60 + mt_px + band] = 1, 1
    t = np.tan(np.radians(pa_deg))
    for x0 in range(60, 480, 60):
        for y0 in (110, 150, 190, 230):
            for dx in range(70):
                y = int(round(y0 + dx * t))
                if x0 + dx < w and y + 2 < 60 + mt_px:
                    fas[y:y + 2, x0 + dx] = 1
    return apo, fas


@pytest.mark.parametrize("mode", ["prob_avg", "watehell"])
def test_known_angle_and_thickness(mode):
    apo, fas = _maps()
    m = g.measure(apo, fas, 0.1, 0.1, g.MODES[mode])
    assert m["ok"]
    assert m["pa_deg"] == pytest.approx(15.0, abs=0.6)
    assert m["mt_mm"] == pytest.approx((200 - 12) * 0.1, abs=0.15)  # inner edge to inner edge


def test_dual_paradigm_known_angle():
    apo, fas = _maps(pa_deg=18.0)
    m = g.measure_dual(apo, fas, 0.1, 0.1, "telemed")
    assert m["pa_deg"] == pytest.approx(18.0, abs=0.7)


def test_empty_maps_give_fallback_not_error():
    z = np.zeros((384, 576), np.float32)
    assert g.measure(z, z, 0.1, 0.1, g.MODES["watehell"])["ok"] is False
    assert g.measure_dual(z, z, 0.1, 0.1, "siemens")["ok"] is False
