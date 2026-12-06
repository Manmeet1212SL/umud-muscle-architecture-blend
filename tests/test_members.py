# SPDX-License-Identifier: GPL-3.0-only
import cv2
import numpy as np
import pandas as pd
import pytest
from umud_blend import members

C = ["pa_deg", "fl_mm", "mt_mm"]


def _image(seed, pa):
    """A crop-type image (10 px/mm ruler at the bottom) whose probability maps the fake network derives from it."""
    rng = np.random.default_rng(seed)
    g = rng.integers(40, 80, (600, 900)).astype(np.uint8)
    g[592:600] = 0
    g[592:600, 50::100] = 255
    g[0, 0], g[0, 1] = seed, pa
    return g


def _fake_net(gray):
    """Stands in for the U-Nets only: bands and dashes at the angle stored in the image."""
    pa, h, w = int(gray[0, 1]), 384, 576
    apo, fas = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    apo[60:72], apo[220:232] = 1, 1
    t = np.tan(np.radians(pa))
    for x0 in range(60, 480, 60):
        for y0 in (90, 130, 170):
            for dx in range(60):
                y = int(round(y0 + dx * t))
                if x0 + dx < w and y + 2 < 218:
                    fas[y:y + 2, x0 + dx] = 1
    return apo, fas


def _write(folder, names):
    folder.mkdir()
    for n, (seed, pa) in names.items():
        cv2.imwrite(str(folder / n), _image(seed, pa))
    return sorted(folder.iterdir())


def _run(files):
    """Members plus the Telemed and N55 change tables, all keyed by image_id."""
    fam = {k: _fake_net for k in ("r34", "eff", "ref", "prv")}
    tabs, telemed, nd = members.run_all(files, fam, [_fake_net] * 5)
    return {**tabs, "telemed": telemed, "n55": nd}


def test_all_members_return_one_row_per_image(tmp_path):
    files = _write(tmp_path / "a", {"one.tif": (1, 12), "two.tif": (2, 20), "three.tif": (3, 16)})
    out = _run(files)
    assert set(out) == {"gate2", "gate3", "gate4", "gate5", "watehell", "eason", "mawra", "telemed", "n55"}
    for k in ("telemed", "n55"):
        f = out.pop(k)
        assert list(f.columns) == ["image_id", "pa_deg", "fl_mm"] and f[["pa_deg", "fl_mm"]].notna().all().all()
    for f in out.values():
        assert list(f.columns) == ["image_id"] + C
        assert sorted(f.image_id) == ["one.tif", "three.tif", "two.tif"]
        assert f[C].notna().all().all()


def test_renamed_and_reordered_images_give_the_same_predictions(tmp_path):
    a = _write(tmp_path / "a", {"one.tif": (1, 12), "two.tif": (2, 20), "three.tif": (3, 16)})
    b = _write(tmp_path / "b", {"q9.tif": (1, 12), "a1.tif": (2, 20), "m5.tif": (3, 16)})
    ra, rb = _run(a), _run(b[::-1])
    name = {"one.tif": "q9.tif", "two.tif": "a1.tif", "three.tif": "m5.tif"}
    for k in ra:
        x = ra[k].assign(image_id=ra[k].image_id.map(name)).set_index("image_id").sort_index()
        y = rb[k].set_index("image_id").sort_index()
        pd.testing.assert_frame_equal(x, y)


def test_single_new_image_works(tmp_path):
    out = _run(_write(tmp_path / "a", {"only.tif": (7, 15)}))
    assert all(len(f) == 1 for f in out.values())


def test_no_images_is_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="no images"):
        members.list_images(tmp_path)
