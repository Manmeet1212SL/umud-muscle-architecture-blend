# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
import pytest
from umud_blend import eason


def test_pennation_angle_is_the_acute_angle_in_physical_coordinates():
    assert eason.pennation_angle(1.0, 0.0, 1.0, 1.0) == pytest.approx(45.0)
    assert eason.pennation_angle(-1.0, 0.0, 1.0, 1.0) == pytest.approx(45.0)
    assert eason.pennation_angle(1.0, 0.0, 2.0, 1.0) == pytest.approx(np.degrees(np.arctan(0.5)))


def test_video_groups_link_any_two_similar_frames_whatever_their_order():
    rng = np.random.default_rng(0)
    a, b = (rng.normal(size=(120, 160)).astype(np.float32) for _ in range(2))
    z = lambda t: ((t - t.mean()) / t.std()).astype(np.float32)
    frames = [z(a), z(b), z(a + 0.05 * rng.normal(size=a.shape)), z(b + 0.05 * rng.normal(size=b.shape))]
    sizes = [(10, 10)] * 4
    g = eason.video_groups(frames, sizes)
    assert g[0] == g[2] and g[1] == g[3] and g[0] != g[1]  # not only neighbours in the list
    h = eason.video_groups(frames[::-1], sizes)
    assert h[0] == h[2] and h[1] == h[3] and h[0] != h[1]
    assert len(set(eason.video_groups(frames, [(10, 10), (10, 10), (10, 11), (10, 11)]))) == 4  # size differs

