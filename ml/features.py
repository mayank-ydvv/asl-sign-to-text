"""Landmark preprocessing shared with web/src/features.ts (spec section 6).

Pure, vectorized NumPy. Math runs in float64 and results are cast to float32, as in the browser
(JS numbers are doubles, buffers are Float32Array). Output must match the browser within 1e-4.
"""
import numpy as np

import config

LEFT, RIGHT = 0, 1  # hand slots, from the signer's point of view
_HANDS = slice(config.N_POSE, config.N_POINTS)


def assign_hands(wrists: np.ndarray, pose_wrists: np.ndarray | None, labels: list[str],
                 xs: np.ndarray) -> list[int]:
    """Slot (LEFT/RIGHT) for each of k <= 2 detected hands; two hands never share a slot.

    wrists: (k, 2) hand wrist xy. pose_wrists: (2, 2) pose left/right wrist xy, or None.
    With a pose: greedy minimum-distance matching of hand wrists to pose wrists.
    Without: MediaPipe handedness label; if both labels agree, the hand further right in the
    (unmirrored) image is the signer's left. xs: (k,) wrist x, used for that tie-break.
    """
    k = len(wrists)
    if k == 0:
        return []
    if pose_wrists is not None:
        d = np.linalg.norm(wrists[:, None, :] - pose_wrists[None, :, :], axis=-1)  # (k, 2)
        h, s = np.unravel_index(np.argmin(d), d.shape)
        slots = [0] * k
        slots[h] = int(s)
        if k == 2:
            slots[1 - h] = 1 - int(s)
        return slots
    slots = [LEFT if lb == config.HANDEDNESS_LEFT_LABEL else RIGHT for lb in labels]
    if k == 2 and slots[0] == slots[1]:
        left = int(np.argmax(xs))
        slots = [LEFT if i == left else RIGHT for i in range(2)]
    return slots


def to_array(pose: np.ndarray | None, hands: list[np.ndarray], labels: list[str],
             w: int, h: int) -> np.ndarray:
    """One frame of MediaPipe output -> raw (49, 3) float32, pixel-proportional coords.

    pose: (33, 3) normalized landmarks or None. hands: list of (21, 3) normalized landmarks.
    labels: handedness category name per hand. Missing parts stay 0.
    """
    scale = np.array([w, h, w], np.float64)
    out = np.zeros((config.N_POINTS, 3), np.float64)
    pose_wrists = None
    if pose is not None:
        out[: config.N_POSE] = pose[config.POSE_IDX] * scale
        pose_wrists = out[[5, 6], :2]  # rows 5, 6 = pose 15 (L wrist), 16 (R wrist)
    if hands:
        hp = np.stack(hands) * scale  # (k, 21, 3)
        slots = assign_hands(hp[:, 0, :2], pose_wrists, labels, hp[:, 0, 0])
        for hand, slot in zip(hp, slots):
            start = config.N_POSE + slot * config.N_HAND
            out[start: start + config.N_HAND] = hand
    return out.astype(np.float32)


def trim(s: np.ndarray) -> np.ndarray:
    """Keep frames from the first to the last with any non-zero hand point; empty if none."""
    has_hand = np.any(s[:, _HANDS] != 0, axis=(1, 2))
    idx = np.flatnonzero(has_hand)
    if idx.size == 0:
        return s[:0]
    return s[idx[0]: idx[-1] + 1]


def normalize(s: np.ndarray) -> np.ndarray:
    """Centre on the shoulders and scale by shoulder width; missing points stay exactly 0."""
    x = s.astype(np.float64)
    mask = np.any(x != 0, axis=-1)  # (F, 49)
    both = mask[:, 1] & mask[:, 2]
    if both.any():
        sh = x[both][:, 1:3, :2]  # (n, 2, 2)
        c = sh.reshape(-1, 2).mean(axis=0)
        w = np.linalg.norm(sh[:, 0] - sh[:, 1], axis=-1).mean() + 1e-6
    else:
        hp = x[:, _HANDS, :2][mask[:, _HANDS]]  # (n, 2) non-zero hand points
        c = hp.mean(axis=0)
        w = (hp.max(axis=0) - hp.min(axis=0)).max() / 3 + 1e-6
    out = np.empty_like(x)
    out[..., :2] = (x[..., :2] - c) / w
    out[..., 2] = x[..., 2] / w
    out = np.clip(out, -config.CLIP_MAX, config.CLIP_MAX) * mask[..., None]
    return out.astype(np.float32)


def resample_idx(n: int, t: int = config.T) -> np.ndarray:
    """round(linspace(0, n-1, t)) with round-half-to-even, in exact integer arithmetic.

    Same as np.round(np.linspace(...)) but immune to float error at .5 ties, so the browser
    can reproduce it exactly.
    """
    if t == 1:
        return np.zeros(1, np.int64)
    num = np.arange(t, dtype=np.int64) * (n - 1)
    den = t - 1
    q, r = np.divmod(num, den)
    up = (2 * r > den) | ((2 * r == den) & (q % 2 == 1))
    return q + up


def resample(s: np.ndarray, t: int = config.T) -> np.ndarray:
    return s[resample_idx(len(s), t)]


def feats(s: np.ndarray) -> np.ndarray:
    """(T, 49, 3) -> (T, 294): positions + frame-to-frame velocities (first velocity = 0)."""
    x = s.reshape(len(s), -1).astype(np.float32)
    v = np.diff(x, axis=0, prepend=x[:1])
    return np.concatenate([x, v], axis=1).astype(np.float32)


def prep(raw: np.ndarray) -> np.ndarray | None:
    """Raw clip (F, 49, 3) -> model input (32, 294), or None if no frame has a hand."""
    s = trim(raw)
    if len(s) == 0:
        return None
    return feats(resample(normalize(s)))


def mirror(s: np.ndarray) -> np.ndarray:
    """Swap left/right (pose pairs and hands) and negate x. Only valid after normalize."""
    out = s[:, config.MIRROR].copy()
    out[..., 0] *= -1
    return out
