# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
import pandas as pd
from umud_blend import runs


def test_runs_ignore_order():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2, 256).astype(np.uint8)
    b = a.copy(); b[:5] ^= 1
    c = rng.integers(0, 2, 256).astype(np.uint8)
    r1 = runs.groups_from_hashes([a, b, c])
    r2 = runs.groups_from_hashes([c, b, a])
    assert r1[0] == r1[1] != r1[2]
    assert r2[2] == r2[1] != r2[0]


def test_smoothing_uses_runs_not_neighbouring_rows():
    df = pd.DataFrame(dict(pa_deg=[10.0, 10.2, 10.4, 10.1], fl_mm=[80.0, 81.0, 82.0, 80.5], mt_mm=[20.0, 20.1, 20.2, 20.0], run=[0, 0, 0, 9]))
    out = runs.smooth(df, weight=1.0)
    assert out.pa_deg.tolist() == [10.2, 10.2, 10.2, 10.1]
    perm = df.iloc[[3, 2, 0, 1]].reset_index(drop=True)
    assert sorted(runs.smooth(perm, weight=1.0).pa_deg) == sorted(out.pa_deg)


def test_smoothing_leaves_frames_that_differ():
    df = pd.DataFrame(dict(pa_deg=[10.0, 14.0], fl_mm=[80.0, 80.0], mt_mm=[20.0, 20.0], run=[0, 0]))
    assert runs.smooth(df, weight=1.0).pa_deg.tolist() == [10.0, 14.0]


def test_content_order_is_independent_of_name(tmp_path):
    import cv2
    for n, v in (("zz.tif", 10), ("aa.tif", 200)):
        cv2.imwrite(str(tmp_path / n), np.full((64, 64), v, np.uint8))
    one = [cv2.imread(str(p), 0)[0, 0] for p in runs.content_order(sorted(tmp_path.glob("*.tif")))]
    (tmp_path / "zz.tif").rename(tmp_path / "00.tif")
    two = [cv2.imread(str(p), 0)[0, 0] for p in runs.content_order(sorted(tmp_path.glob("*.tif")))]
    assert one == two
