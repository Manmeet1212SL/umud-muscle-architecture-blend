# SPDX-License-Identifier: GPL-3.0-only
import re
from pathlib import Path
import pandas as pd
import pytest
from umud_blend import blend

ROOT = Path(__file__).resolve().parents[1]
C = ["pa_deg", "fl_mm", "mt_mm"]


def _f(pa, fl, mt, ids=("b", "a")):
    return pd.DataFrame(dict(image_id=list(ids), pa_deg=pa, fl_mm=fl, mt_mm=mt))


def test_final_joins_on_id_not_row_order():
    cfg = blend.load_config()
    a = _f([10.0, 20.0], [80.0, 90.0], [20.0, 30.0], ids=("x", "y"))
    b = _f([22.0, 12.0], [92.0, 82.0], [32.0, 22.0], ids=("y", "x"))
    out = blend.final(a, b, cfg).set_index("image_id")
    w = cfg["ours_weight"]
    assert out.pa_deg["x"] == pytest.approx(w * 10 + (1 - w) * 12, abs=1e-3)


def test_final_rejects_mismatched_ids():
    with pytest.raises(ValueError):
        blend.final(_f(1.0, 2.0, 3.0), _f(1.0, 2.0, 3.0, ids=("b", "q")), blend.load_config())


def test_output_is_clipped_to_published_ranges():
    cfg = blend.load_config()
    out = blend.final(_f(99.0, 999.0, 99.0), _f(99.0, 999.0, 99.0), cfg)
    assert out[C].max().tolist() == [45.0, 200.0, 50.0]


def test_no_file_names_or_pasted_tables_in_the_code():
    for p in (ROOT / "src").rglob("*.py"):
        s = p.read_text(encoding="utf-8")
        assert not re.search(r"IMG_\d|\b309\b", s), p
        assert max(len(l) for l in s.splitlines() or [""]) < 400, p
