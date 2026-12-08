import numpy as np
import pytest

import config
import negatives as N

HANDS = slice(config.N_POSE, config.N_POINTS)


def clip(n=40, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.normal(0, 1, (n, config.N_POINTS, 3)).astype(np.float32)
    s[: n // 4, config.RIGHT_HAND] = 0  # right hand appears late
    return s


def test_pieces_are_short_ends_of_the_clip():
    rng = np.random.default_rng(1)
    s = clip()
    for _ in range(20):
        a, b = N.lead_in(s, rng), N.lead_out(s, rng)
        assert config.MIN_FRAMES <= len(a) <= round(len(s) * config.NEG_PART[1])
        np.testing.assert_array_equal(a, s[: len(a)])
        np.testing.assert_array_equal(b, s[len(s) - len(b):])


def test_bridge_never_interpolates_missing_points():
    a, b = clip()[0], clip(seed=1)[-1]  # a has no right hand, b has one
    br = N.bridge(a, b, 4)
    assert np.all(br[:, config.RIGHT_HAND] == 0)
    assert np.all(br[:, config.LEFT_HAND] != 0)
    np.testing.assert_allclose(br[1, 0], a[0] + 2 / 5 * (b[0] - a[0]), rtol=1e-6)


def test_transition_joins_end_and_start():
    rng = np.random.default_rng(2)
    a, b = clip(seed=3), clip(seed=4)
    t = N.transition(a, b, rng)
    assert t.dtype == np.float32
    assert np.any(np.all(t == a[-1], axis=(1, 2))) and np.any(np.all(t == b[0], axis=(1, 2)))


def test_still_hands_move_a_little_and_keep_missing_points_zero():
    rng = np.random.default_rng(5)
    s = clip()
    st = N.still(s, 30, rng)
    assert st.shape == (30, config.N_POINTS, 3)
    present = np.any(st[0] != 0, axis=-1)
    assert np.all(st[:, ~present] == 0)
    v = np.abs(np.diff(st[:, present], axis=0))
    assert v.min() >= 0 and 0 < np.median(v) < 0.05  # never frozen, never jumping


def test_sample_returns_valid_sequences():
    rng = np.random.default_rng(6)
    clips = [clip(n, seed=n) for n in (20, 40, 60)]
    for _ in range(50):
        s = N.sample(clips, rng)
        assert s.ndim == 3 and s.shape[1:] == (config.N_POINTS, 3)
        assert len(s) in (20, 40, 60)  # length of one of the clips
        assert np.any(s[:, HANDS] != 0)


def test_stretch_interpolates_and_keeps_missing_points():
    s = clip(8)
    st = N.stretch(s, 29)  # 8 -> 29 frames: every 4th output frame is an input frame
    assert st.shape == (29, config.N_POINTS, 3)
    np.testing.assert_allclose(st[::4], s, rtol=1e-6)
    np.testing.assert_allclose(st[2, config.LEFT_HAND], (s[0, config.LEFT_HAND] + s[1, config.LEFT_HAND]) / 2,
                               rtol=1e-5)
    assert len(np.unique(st[:, config.LEFT_HAND].reshape(29, -1), axis=0)) == 29  # no duplicates
    assert np.all(st[:4, config.RIGHT_HAND] == 0)  # right hand missing in frames 0-1: not invented


def stream(n, hands_from, hands_to, seed=0):
    """Raw talking stream (pose + hands in [0.2, 0.8]) with hands only in frames [hands_from, hands_to)."""
    x = np.random.default_rng(seed).uniform(0.2, 0.8, (n, config.N_POINTS, 3)).astype(np.float32)
    x[:hands_from, HANDS] = 0
    x[hands_to:, HANDS] = 0
    return x


def test_talking_windows_are_trimmed_normalized_and_resampled_to_sign_fps():
    rng = np.random.default_rng(2)
    x = stream(300, 100, 200)
    for _ in range(30):
        w = N.talking([(x, 50.0)], 20, rng)  # 20 frames at 25 fps = 40 raw frames at 50 fps
        assert len(w) == 20  # stretched back after trimming
        assert np.all(np.any(w[[0, -1]][:, HANDS] != 0, axis=(1, 2)))  # starts and ends with a hand
        assert np.abs(w).max() <= config.CLIP_MAX


def test_talking_skips_streams_without_hands():
    rng = np.random.default_rng(3)
    w = N.talking([(stream(100, 0, 0), 25.0), (stream(100, 0, 100, seed=1), 25.0)], 30, rng)
    assert len(w) == 30
    with pytest.raises(ValueError):
        N.talking([(stream(100, 0, 0), 25.0)], 30, rng)


def test_sample_uses_talking_footage_by_share():
    rng = np.random.default_rng(4)
    clips = [clip(40, s) for s in range(3)]
    talk = [(stream(200, 0, 200, seed=9), 25.0)]
    calls = []
    real = N.talking
    N.talking = lambda *a: calls.append(1) or real(*a)
    try:
        for _ in range(200):
            N.sample(clips, rng, talk, 0.5)
        n_half = len(calls)
        for _ in range(50):
            N.sample(clips, rng, talk, 0.0)
    finally:
        N.talking = real
    assert 70 < n_half < 130 and len(calls) == n_half
