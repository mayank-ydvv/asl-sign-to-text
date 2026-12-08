""""Not a sign" examples cut from sign clips, for the extra model output (config.NONE_CLASS).

All functions take normalized, trimmed clips (F, 49, 3) from one split and return a sequence of the
same form. Missing points stay exactly 0 (never interpolated from or to a missing point).
  lead_in / lead_out: the first / last NEG_PART of a clip (hands rising or lowering, sign unfinished)
  transition: the end of one clip, a short bridge, the start of another (the gap between two signs)
  still: one frame held with landmark-level jitter and a slow drift (hands resting in view)
  talking: a window of real footage of people talking and gesturing (talking.py)
sample() then stretches each negative (by interpolation, so frames stay distinct) to the length of a
random clip: otherwise few distinct frames, e.g. a sign at a low frame rate, would mean "not a sign".
"""
import numpy as np

import config
import features as F

SIGN_FPS = 25.0  # frame rate of most WLASL clips; talking windows are resampled to it

_HANDS = slice(config.N_POSE, config.N_POINTS)


def stretch(s: np.ndarray, n: int) -> np.ndarray:
    """Resample s to n frames by linear interpolation; a point missing on either side is not
    interpolated (the nearer frame is used)."""
    t = np.linspace(0, len(s) - 1, n)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, len(s) - 1)
    w = (t - i0)[:, None, None]
    a, b = s[i0].astype(np.float64), s[i1].astype(np.float64)
    both = (np.any(a != 0, axis=-1) & np.any(b != 0, axis=-1))[..., None]
    out = np.where(both, (1 - w) * a + w * b, np.where(w < 0.5, a, b))
    return out.astype(np.float32)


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


def talking(streams: list[tuple[np.ndarray, float]], n: int, rng: np.random.Generator) -> np.ndarray:
    """n frames (at SIGN_FPS) of a random raw talking stream (landmarks, fps), trimmed and normalized
    like a sign clip, then stretched back to n frames (trimming shortens it; see stretch()). Windows
    with fewer than MIN_FRAMES frames between the first and last hand are skipped."""
    for _ in range(1000):
        x, fps = streams[rng.integers(len(streams))]
        m = max(1, round(n * fps / SIGN_FPS))
        if len(x) < m:
            continue
        start = rng.integers(0, len(x) - m + 1)
        w = F.trim(x[start: start + m][F.resample_idx(m, n)])
        if len(w) >= config.MIN_FRAMES:
            return stretch(F.normalize(w), n)
    raise ValueError("no talking window with hands")


def sample(clips: list[np.ndarray], rng: np.random.Generator,
           talk: list[tuple[np.ndarray, float]] | None = None, talk_share: float = 0.0) -> np.ndarray:
    """One random negative, as long as a random clip: from talking footage with probability
    talk_share (when given), else one of the kinds cut from clips, each equally likely."""
    if talk and talk_share > 0 and rng.random() < talk_share:
        return talking(talk, len(clips[rng.integers(len(clips))]), rng)
    s = _sample(clips, rng)  # (draw order kept from before talking footage, for reproducibility)
    return stretch(s, len(clips[rng.integers(len(clips))]))


def _sample(clips: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    kind = rng.integers(4)
    s = clips[rng.integers(len(clips))]
    if kind == 0:
        return lead_in(s, rng)
    if kind == 1:
        return lead_out(s, rng)
    if kind == 2:
        return transition(s, clips[rng.integers(len(clips))], rng)
    return still(s, len(s), rng)
