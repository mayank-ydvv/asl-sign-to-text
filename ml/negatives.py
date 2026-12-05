""""Not a sign" examples cut from sign clips, for the extra model output (config.NONE_CLASS).

All functions take normalized, trimmed clips (F, 49, 3) from one split and return a sequence of the
same form. Missing points stay exactly 0 (never interpolated from or to a missing point).
  lead_in / lead_out: the first / last NEG_PART of a clip (hands rising or lowering, sign unfinished)
  transition: the end of one clip, a short bridge, the start of another (the gap between two signs)
  still: one frame held with landmark-level jitter and a slow drift (hands resting in view)
"""
import numpy as np

import config

_HANDS = slice(config.N_POSE, config.N_POINTS)


def _piece(n: int, rng: np.random.Generator) -> int:
    return min(n, max(config.MIN_FRAMES, round(n * rng.uniform(*config.NEG_PART))))


def lead_in(s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return s[: _piece(len(s), rng)]


def lead_out(s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return s[len(s) - _piece(len(s), rng):]


def bridge(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """n frames moving linearly from frame a to frame b; points missing in either stay 0."""
    both = np.any(a != 0, axis=-1) & np.any(b != 0, axis=-1)  # (49,)
    t = (np.arange(1, n + 1) / (n + 1))[:, None, None]
    return ((1 - t) * a + t * b) * both[None, :, None]


def transition(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    tail, head = a[len(a) - _piece(len(a), rng):], b[: _piece(len(b), rng)]
    mid = bridge(tail[-1], head[0], int(rng.integers(2, 7)))
    return np.concatenate([tail, mid, head]).astype(np.float32)


def still(s: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """One frame of s with a hand, held for n frames with per-frame jitter and a slow drift."""
    with_hand = np.flatnonzero(np.any(s[:, _HANDS] != 0, axis=(1, 2)))
    f = s[rng.choice(with_hand)].astype(np.float64)
    mask = np.any(f != 0, axis=-1)[None, :, None]
    drift = rng.uniform(-0.1, 0.1, 3) * np.linspace(0, 1, n)[:, None, None]
    noise = rng.normal(0, config.NEG_JITTER, (n, config.N_POINTS, 3))
    out = np.clip(f[None] + drift + noise, -config.CLIP_MAX, config.CLIP_MAX) * mask
    return out.astype(np.float32)


def sample(clips: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """One random negative from clips (each kind equally likely)."""
    kind = rng.integers(4)
    s = clips[rng.integers(len(clips))]
    if kind == 0:
        return lead_in(s, rng)
    if kind == 1:
        return lead_out(s, rng)
    if kind == 2:
        return transition(s, clips[rng.integers(len(clips))], rng)
    n = len(clips[rng.integers(len(clips))])  # same length distribution as the clips
    return still(s, max(config.MIN_FRAMES, round(n * rng.uniform(*config.AUG_CROP))), rng)
