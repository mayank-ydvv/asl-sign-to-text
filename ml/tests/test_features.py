import numpy as np
import pytest

import config
import features as F

rng = np.random.default_rng(0)


def clip(n=20, hands=True, pose=True):
    """Random raw clip with pose + both hands present in every frame."""
    s = rng.uniform(100, 500, (n, 49, 3)).astype(np.float32)
    if not pose:
        s[:, : config.N_POSE] = 0
    if not hands:
        s[:, config.N_POSE:] = 0
    return s


# ---- trim ----
def test_trim_drops_leading_and_trailing_no_hand_frames():
    s = clip(10)
    s[:2, 7:] = 0
    s[8:, 7:] = 0
    s[5, 7:] = 0  # an inner gap is kept
    out = F.trim(s)
    assert len(out) == 6
    np.testing.assert_array_equal(out, s[2:8])


def test_trim_all_empty_returns_empty():
    assert F.trim(clip(10, hands=False)).shape == (0, 49, 3)
    assert F.prep(clip(10, hands=False)) is None


# ---- normalize ----
def test_normalize_translation_and_scale_invariant():
    s = clip(15)
    s[3, 28:] = 0  # a missing right hand in one frame
    moved = s.copy()
    m = np.any(s != 0, axis=-1)
    moved[..., :2] = s[..., :2] * 2.5 + np.array([40.0, -70.0], np.float32)
    moved[..., 2] = s[..., 2] * 2.5
    moved *= m[..., None]
    np.testing.assert_allclose(F.normalize(moved), F.normalize(s), atol=1e-5)


def test_normalize_keeps_missing_points_zero():
    s = clip(8)
    s[2, 7:28] = 0
    s[4, :7] = 0
    out = F.normalize(s)
    assert np.all(out[2, 7:28] == 0) and np.all(out[4, :7] == 0)
    assert np.all(np.abs(out) <= config.CLIP_MAX)


def test_normalize_centres_on_shoulders():
    s = clip(5)
    out = F.normalize(s)
    centre = out[:, 1:3, :2].reshape(-1, 2).mean(axis=0)
    np.testing.assert_allclose(centre, 0, atol=1e-5)


def test_normalize_without_pose_uses_hand_fallback():
    s = clip(6, pose=False)
    out = F.normalize(s)
    assert np.all(out[:, :7] == 0)
    assert np.isfinite(out).all() and np.abs(out[:, 7:, :2]).max() > 0.5


# ---- resample ----
@pytest.mark.parametrize("n", [1, 2, 5, 31, 32, 33, 64, 97, 300])
def test_resample_length_and_endpoints(n):
    s = np.arange(n, dtype=np.float32)[:, None, None] * np.ones((1, 49, 3), np.float32)
    out = F.resample(s)
    assert out.shape == (32, 49, 3)
    assert out[0, 0, 0] == 0 and out[-1, 0, 0] == n - 1
    assert np.all(np.diff(out[:, 0, 0]) >= 0)


def test_resample_idx_matches_numpy_round():
    for n in range(1, 600):
        np.testing.assert_array_equal(F.resample_idx(n), np.round(np.linspace(0, n - 1, 32)))


def test_resample_idx_rounds_half_to_even():
    # t=3, n=4 -> [0, 1.5, 3] -> [0, 2, 3];  n=6 -> [0, 2.5, 5] -> [0, 2, 5]
    np.testing.assert_array_equal(F.resample_idx(4, 3), [0, 2, 3])
    np.testing.assert_array_equal(F.resample_idx(6, 3), [0, 2, 5])


# ---- feats / prep ----
def test_feats_shape_and_velocity():
    s = F.resample(F.normalize(clip(40)))
    f = F.feats(s)
    assert f.shape == (32, 294) and f.dtype == np.float32
    np.testing.assert_array_equal(f[0, 147:], 0)
    np.testing.assert_allclose(f[5, 147:], f[5, :147] - f[4, :147], atol=1e-6)


def test_prep_output():
    out = F.prep(clip(50))
    assert out.shape == (32, 294) and out.dtype == np.float32


# ---- mirror ----
def test_mirror_twice_is_identity():
    s = F.normalize(clip(10))
    np.testing.assert_array_equal(F.mirror(F.mirror(s)), s)


def test_mirror_swaps_hands_and_negates_x():
    s = F.normalize(clip(4))
    m = F.mirror(s)
    np.testing.assert_array_equal(m[:, 7:28, 0], -s[:, 28:49, 0])
    np.testing.assert_array_equal(m[:, 7:28, 1:], s[:, 28:49, 1:])
    np.testing.assert_array_equal(m[:, 1], s[:, 2] * [-1, 1, 1])


# ---- hand assignment ----
POSE_WRISTS = np.array([[400.0, 300.0], [200.0, 300.0]])  # signer's L wrist on image right


def test_assign_hands_by_pose_distance():
    wrists = np.array([[210.0, 310.0], [390.0, 290.0]])  # near R, near L
    assert F.assign_hands(wrists, POSE_WRISTS, ["x", "x"], wrists[:, 0]) == [F.RIGHT, F.LEFT]
    one = np.array([[405.0, 300.0]])
    assert F.assign_hands(one, POSE_WRISTS, ["x"], one[:, 0]) == [F.LEFT]


def test_assign_hands_never_share_a_slot():
    wrists = np.array([[395.0, 300.0], [380.0, 300.0]])  # both nearest the left wrist
    slots = F.assign_hands(wrists, POSE_WRISTS, ["x", "x"], wrists[:, 0])
    assert sorted(slots) == [F.LEFT, F.RIGHT] and slots[0] == F.LEFT


def test_assign_hands_without_pose_uses_label(monkeypatch):
    monkeypatch.setattr(config, "HANDEDNESS_LEFT_LABEL", "Right")
    w = np.array([[100.0, 0.0], [300.0, 0.0]])
    assert F.assign_hands(w, None, ["Left", "Right"], w[:, 0]) == [F.RIGHT, F.LEFT]
    # same label twice -> the hand further right in the image is the signer's left
    assert F.assign_hands(w, None, ["Left", "Left"], w[:, 0]) == [F.RIGHT, F.LEFT]


def test_to_array_layout():
    pose = rng.uniform(0, 1, (33, 3))
    pose[15, :2] = [0.7, 0.5]  # signer's left wrist (image right)
    pose[16, :2] = [0.3, 0.5]
    left = rng.uniform(0, 1, (21, 3)); left[0, :2] = [0.71, 0.5]
    right = rng.uniform(0, 1, (21, 3)); right[0, :2] = [0.29, 0.5]
    out = F.to_array(pose, [right, left], ["a", "b"], 640, 480)
    assert out.shape == (49, 3) and out.dtype == np.float32
    np.testing.assert_allclose(out[0], pose[0] * [640, 480, 640], rtol=1e-6)
    np.testing.assert_allclose(out[7:28], left * [640, 480, 640], rtol=1e-6)
    np.testing.assert_allclose(out[28:49], right * [640, 480, 640], rtol=1e-6)
    assert np.all(F.to_array(None, [], [], 640, 480) == 0)
