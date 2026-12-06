# SPDX-License-Identifier: GPL-3.0-only
"""Frames of one video, found from image content, and smoothing inside each video."""
import hashlib

import cv2
import numpy as np

COLS = ["pa_deg", "fl_mm", "mt_mm"]
SAME = dict(pa_deg=1.0, fl_mm=3.5, mt_mm=0.8)  # frames closer than this in all three are smoothed together


def read_gray(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise ValueError(f"cannot read image {path}")
    return g


def content_order(files):
    """Order by pixel hash, so neither file names nor input order can change a result."""
    return sorted(files, key=lambda p: hashlib.sha256(read_gray(p).tobytes()).hexdigest())


def dhash(g, n=16):
    s = cv2.resize(g, (n + 1, n), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (s[:, 1:] > s[:, :-1]).ravel()


def groups_from_hashes(hs, max_dist=12):
    parent = list(range(len(hs)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    hs = np.array(hs, dtype=np.uint8)
    for i in range(len(hs)):
        for j in np.nonzero((hs[i + 1:] != hs[i]).sum(1) <= max_dist)[0] + i + 1:
            parent[find(j)] = find(i)
    return np.array([find(i) for i in range(len(hs))])


def smooth(df, weight):
    """Pull frames of one run toward their median where they agree; chains of agreeing frames form one group."""
    out = df.copy()
    for _, g in df.groupby("run"):
        left = list(g.index)
        while left:
            group, todo = [], [left.pop(0)]
            while todo:
                i = todo.pop()
                group.append(i)
                near = [j for j in left if all(abs(df.loc[i, c] - df.loc[j, c]) < SAME[c] for c in COLS)]
                left = [j for j in left if j not in near]
                todo += near
            for c in COLS:
                out.loc[group, c] = (1 - weight) * df.loc[group, c] + weight * df.loc[group, c].median()
    return out
