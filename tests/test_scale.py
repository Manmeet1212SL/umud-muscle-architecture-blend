# SPDX-License-Identifier: GPL-3.0-only
import cv2
import numpy as np
import pytest
from umud_blend import scale


def _img(h, w, top, side=0):
    g = np.full((h, w), 30, np.uint8)
    g[:30] = top
    g[100:h - 20, 90:140] = side
    return g


@pytest.mark.parametrize("gray,expected", [
    (_img(800, 1200, 0), "lumify"),
    (_img(800, 1200, 5), "siemens"),
    (_img(800, 1200, 11, 56), "telemed"),
    (_img(644, 1088, 40, 56), "telemed"),
    (_img(853, 1069, 50, 60), "crop"),
])
def test_layout_comes_from_pixels(gray, expected):
    assert scale.layout(gray) == expected


def test_regular_train_reads_tick_spacing():
    spacing, steps, first, last = scale.regular_train(np.array([10.0, 60.0, 110.0, 160.0]))
    assert (spacing, steps, first, last) == (50.0, 3, 10.0, 160.0)


@pytest.mark.parametrize("text,mm", [("4.5 cm", 45.0), ("40 mm", 40.0), ("3,5cm", 35.0)])
def test_parse_depth(text, mm):
    assert scale.parse_depth_mm(text) == pytest.approx(mm)


def test_crop_scale_from_bottom_ruler(tmp_path):
    g = np.full((853, 1069), 60, np.uint8)
    g[845:853] = 0
    g[845:853, 50::100] = 255  # 100 px per cm
    p = tmp_path / "any_name.tif"
    cv2.imwrite(str(p), g)
    s = scale.measure_scales([p])
    assert s.sx[0] == pytest.approx(10.0) and s.sy[0] == pytest.approx(10.0)


def test_unreadable_scale_falls_back_instead_of_stopping(tmp_path):
    good = np.full((853, 1069), 60, np.uint8)
    good[845:853] = 0
    good[845:853, 50::100] = 255
    bad = np.full((700, 1069), 60, np.uint8)  # no ruler, no other image of its height
    cv2.imwrite(str(tmp_path / "a.tif"), good)
    cv2.imwrite(str(tmp_path / "b.tif"), bad)
    s = scale.measure_scales([tmp_path / "a.tif", tmp_path / "b.tif"])
    assert s[["sx", "sy"]].notna().all().all()
    assert s.scale_src.tolist() == ["image", "fallback"]


def test_host_aspect_for_telemed_1200():
    assert scale.TELEMED_1200_HOST_ASPECT == pytest.approx((1200 / 1088) / (800 / 644))
