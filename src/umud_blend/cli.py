# SPDX-License-Identifier: GPL-3.0-only
"""Command line: `ours` (raw images to our half), `public` (constants on the public build), `blend` (both to a submission)."""
import argparse
from pathlib import Path

import pandas as pd

from . import blend, chain, members, nets

# Public notebook "UMUD geometry-first solution LB 0.215" (Gaddam ShivaTeja, GPL-3.0), section 6: one value per scanner.
PUBLIC_CONSTANTS = {
    "telemed_artus_1200x800": {"pa_deg": -0.75, "mt_mm": 0.325},
    "telemed_artus_1088x644": {"pa_deg": 1.1},
    "siemens_juniper": {"pa_deg": 0.85},
    "philips_lumify": {"pa_deg": 0.5},
}


def add_public_constants(df, group_of):
    out = df.copy()
    for i, name in out.image_id.items():
        for c, x in PUBLIC_CONSTANTS.get(group_of[name], {}).items():
            lo, hi = blend.RANGES[c]
            out.loc[i, c] = min(max(out.loc[i, c] + x, lo + 0.001), hi - 0.001)
    return out


def _parser():
    ap = argparse.ArgumentParser(prog="umud_blend", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("ours", help="raw images to our half of the blend")
    o.add_argument("--images", required=True)
    o.add_argument("--weights", required=True)
    o.add_argument("--out", required=True)
    o.add_argument("--members-dir", help="also write each member's table here")
    p = sub.add_parser("public", help="add the public notebook's scanner constants to its build output")
    p.add_argument("--build-csv", required=True)
    p.add_argument("--layout-csv", required=True)
    p.add_argument("--out", required=True)
    b = sub.add_parser("blend", help="our half and the public half to a submission")
    b.add_argument("--ours", required=True)
    b.add_argument("--public", required=True)
    b.add_argument("--out", required=True)
    for s in (o, b):
        s.add_argument("--config", default=str(blend.CONFIG))
    return ap


def main(argv=None):
    a = _parser().parse_args(argv)
    if a.cmd == "ours":
        files = members.list_images(a.images)
        tabs, telemed, nd = members.run_all(files, nets.load_families(a.weights), nets.load_folds(a.weights),
                                            log=lambda m: print(m, flush=True))
        if a.members_dir:
            Path(a.members_dir).mkdir(parents=True, exist_ok=True)
            for k, t in {**tabs, "telemed_change": telemed, "n55_change": nd}.items():
                t.sort_values("image_id").to_csv(Path(a.members_dir) / f"{k}.csv", index=False)
        out = chain.build(tabs, nd, telemed, blend.load_config(a.config)).sort_values("image_id")
    elif a.cmd == "public":
        lay = pd.read_csv(a.layout_csv).set_index("image_id")
        out = add_public_constants(pd.read_csv(a.build_csv), lay["group"].to_dict())
    else:
        out = blend.final(pd.read_csv(a.ours), pd.read_csv(a.public), blend.load_config(a.config)).sort_values("image_id")
    if out[blend.COLS].isna().any().any():
        raise ValueError("predictions contain missing values")
    out.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(out)} rows")
