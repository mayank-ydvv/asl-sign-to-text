"""Replay clips through the live recognizer rule (web/src/recognizer.ts) with the shipped slr.onnx.

Each clip is played at its video's frame rate, followed by 0.5 s without hands (the signer lowers
their hands). Every PREDICT_EVERY frames the last WINDOW_S seconds are classified; a word is
accepted after VOTES agreeing predictions above the threshold. Reports, per threshold, how many
clips produce the right first word, a wrong word, or nothing.

Usage: python ml/simulate_live.py [--split val] [--votes 3] [--thresholds 0.4 0.5 0.6 0.7 0.8]
"""
import argparse
from collections import Counter

import numpy as np
import onnxruntime as ort

import check_data
import config
import features as F
import wlasl

RING = 96


def windows(raw: np.ndarray, fps: float, every: int, window_s: float) -> list[np.ndarray | None]:
    """Model input for every prediction step (None = too few frames or no hands -> vote NONE)."""
    ts = np.arange(len(raw)) * 1000 / fps
    out = []
    for i in range(every - 1, len(raw), every):
        lo = max(0, i - RING + 1)
        sel = np.flatnonzero(ts[lo: i + 1] >= ts[i] - window_s * 1000) + lo
        win = raw[sel]
        out.append(F.prep(win) if len(win) >= config.MIN_WINDOW_FRAMES else None)
    return out


def first_accept(probs: list[np.ndarray | None], threshold: float, votes: int) -> int:
    """First accepted class under the threshold + unanimous-votes rule, or -1."""
    hist: list[int] = []
    for p in probs:
        v = int(p.argmax()) if p is not None and p.max() > threshold else -1
        hist = (hist + [v])[-votes:]
        if len(hist) == votes and v >= 0 and all(h == v for h in hist):
            return v
    return -1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="val")
    ap.add_argument("--votes", type=int, default=config.VOTES)
    ap.add_argument("--every", type=int, default=config.PREDICT_EVERY)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.4, 0.5, 0.6, 0.7, 0.8])
    a = ap.parse_args()

    sess = ort.InferenceSession(str(config.WEB_MODELS_DIR / "slr.onnx"), providers=["CPUExecutionProvider"])
    clips = []
    for path in sorted((config.DATA_DIR / a.split).glob("*.npy")):
        vid, label = path.stem.rsplit("_", 1)
        raw = np.load(path)
        if len(F.trim(raw)) < config.MIN_FRAMES:
            continue
        fps = (check_data.probe(wlasl.video_path(config.VIDEO_DIR, vid)) or (0, 25.0))[1]
        tail = np.repeat(raw[-1:], round(0.5 * fps), axis=0)
        tail[:, config.N_POSE:] = 0  # hands lowered
        xs = windows(np.concatenate([raw, tail]), fps, a.every, config.WINDOW_S)
        batch = np.stack([x for x in xs if x is not None]) if any(x is not None for x in xs) else None
        logits = iter(sess.run(["logits"], {"x": batch})[0]) if batch is not None else iter(())
        probs = []
        for x in xs:
            if x is None:
                probs.append(None)
            else:
                z = next(logits)
                e = np.exp(z - z.max())
                probs.append(e / e.sum())
        clips.append((int(label), probs))

    print(f"{a.split}: {len(clips)} clips, window {config.WINDOW_S}s, predict every {a.every}, "
          f"votes {a.votes}")
    print(f"{'threshold':>9} {'correct':>9} {'wrong':>7} {'nothing':>8}  precision")
    for t in a.thresholds:
        c = Counter()
        for label, probs in clips:
            acc = first_accept(probs, t, a.votes)
            c["nothing" if acc < 0 else "correct" if acc == label else "wrong"] += 1
        n = len(clips)
        decided = c["correct"] + c["wrong"]
        prec = 100 * c["correct"] / decided if decided else float("nan")
        print(f"{t:>9.2f} {100 * c['correct'] / n:>8.1f}% {100 * c['wrong'] / n:>6.1f}% "
              f"{100 * c['nothing'] / n:>7.1f}%  {prec:.1f}%")


if __name__ == "__main__":
    main()
