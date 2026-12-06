# SPDX-License-Identifier: GPL-3.0-only
import pandas as pd
import pytest
from umud_blend import cli


def test_public_constants_are_added_per_scanner_group():
    pub = pd.DataFrame(dict(image_id=["a", "b", "c"], pa_deg=[10.0, 10.0, 10.0], fl_mm=[80.0] * 3, mt_mm=[20.0] * 3))
    group = {"a": "telemed_artus_1200x800", "b": "philips_lumify", "c": "legacy_512"}
    out = cli.add_public_constants(pub, group).set_index("image_id")
    assert out.pa_deg.round(3).to_dict() == {"a": 9.25, "b": 10.5, "c": 10.0}
    assert out.mt_mm.round(3).to_dict() == {"a": 20.325, "b": 20.0, "c": 20.0}
    assert (out.fl_mm == 80.0).all()


def test_missing_weights_folder_is_a_clear_error(tmp_path):
    import cv2
    import numpy as np
    (tmp_path / "img").mkdir()
    cv2.imwrite(str(tmp_path / "img" / "x.tif"), np.zeros((100, 100), np.uint8))
    with pytest.raises(ValueError, match="checkpoints"):
        cli.main(["ours", "--images", str(tmp_path / "img"), "--weights", str(tmp_path), "--out", str(tmp_path / "o.csv")])


def test_blend_command_writes_the_submission(tmp_path):
    a = pd.DataFrame(dict(image_id=["a", "b"], pa_deg=[10.0, 20.0], fl_mm=[80.0, 90.0], mt_mm=[20.0, 25.0]))
    a.to_csv(tmp_path / "ours.csv", index=False)
    a.iloc[::-1].to_csv(tmp_path / "pub.csv", index=False)
    cli.main(["blend", "--ours", str(tmp_path / "ours.csv"), "--public", str(tmp_path / "pub.csv"), "--out", str(tmp_path / "s.csv")])
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "s.csv"), a)
