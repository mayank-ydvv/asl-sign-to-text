"""Replay clips through the live recognizer rule (web/src/recognizer.ts) with an ONNX model.

The rule, as in the browser: every PREDICT_EVERY frames the last WINDOW_S seconds are classified;
a word is accepted after VOTES agreeing predictions above the threshold, the buffer is then cleared,
and the same word is accepted again only after the hands were gone for REPEAT_GAP_FRAMES frames.
With a "not a sign" output, a window where it beats every word votes for nothing.

Counts every accepted word, not only the first: per threshold, the share of clips whose word was
accepted, wrong words per clip, clips with nothing, and precision (right words / all words).

  python ml/simulate_live.py [--split val] [--model PATH] [--decimate 2]
      Dataset clips at their video fps, each followed by 0.5 s without hands (camera use).
      --decimate k keeps every k-th frame (k=2: 12.5 fps), to check low frame rates.
  python ml/simulate_live.py --videos DIR [--model PATH]
      Video files DIR/<word>/<id>.mp4 (landmarks cached next to them as .npy), each decided at
      the end like the app's video-file mode.
  python ml/simulate_live.py --talking val [--model PATH]
      Talking/gesturing footage (talking.py split): every accepted word is wrong; prints words per
      minute.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort

import check_data
import config
import features as F
import talking
import wlasl

RING = 96  # RING_CAPACITY in web/src/config.ts
_HANDS = slice(config.N_POSE, config.N_POINTS)


class Model:
    """ONNX session with a cache of window probabilities (windows repeat across thresholds)."""

    def __init__(self, path: Path):
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.n_out = self.sess.get_outputs()[0].shape[1]
        self.cache: dict = {}

    def probs(self, key, win: np.ndarray) -> np.ndarray:
        if key not in self.cache:
            z = self.sess.run(["logits"], {"x": F.prep(win)[None]})[0][0].astype(np.float64)
            e = np.exp(z - z.max())
            self.cache[key] = e / e.sum()
        return self.cache[key]


def best_guess(p: np.ndarray) -> tuple[int, float]:
    """(word, probability), or (-1, p_none) when "not a sign" beats every word (bestGuess in TS)."""
    i = int(p[: config.N_CLASSES].argmax())
    if len(p) > config.N_CLASSES and p[config.NONE_CLASS] >= p[i]:
        return -1, float(p[config.NONE_CLASS])
    return i, float(p[i])


def run_live(model: Model, raw: np.ndarray, fps: float, threshold: float, votes: int, every: int,
             clip_key, final: bool, accepted_probs: list | None = None) -> list[int]:
    """Accepted classes for one clip, in order (Recognizer.step/decide/finish/decideFinal).
    accepted_probs, if given, gets the probabilities of each accepting window."""
    ts = np.arange(len(raw)) * 1000 / fps
    has_hand = np.any(raw[:, _HANDS] != 0, axis=(1, 2))
    ring_start = 0  # first frame still in the ring (cleared on accept)
    hist: list[int] = []
    no_hand, last, hands_left = 0, -1, True
    out: list[int] = []

    def window(i: int) -> np.ndarray | None:
        lo = max(ring_start, i - RING + 1)
        sel = np.flatnonzero(ts[lo: i + 1] >= ts[i] - config.WINDOW_S * 1000) + lo
        if len(sel) < config.MIN_WINDOW_FRAMES or not has_hand[sel].any():
            return None
        return sel

    for i in range(len(raw)):
        if has_hand[i]:
            no_hand = 0
        else:
            no_hand += 1
            if no_hand >= config.REPEAT_GAP_FRAMES:
                hands_left = True
        if (i + 1) % every:
            continue
        sel = window(i)
        if sel is None:
            hist = (hist + [-1])[-votes:]
            continue
        probs = model.probs((clip_key, sel[0], sel[-1]), raw[sel])
        w, p = best_guess(probs)
        v = w if w >= 0 and p > threshold else -1
        hist = (hist + [v])[-votes:]
        if v < 0 or len(hist) < votes or any(h != v for h in hist) or (v == last and not hands_left):
            continue
        out.append(v)
        if accepted_probs is not None:
            accepted_probs.append(probs)
        last, hands_left, hist, ring_start = v, False, [], i + 1
    if final and len(raw):
        sel = window(len(raw) - 1)
        if sel is not None:
            probs = model.probs((clip_key, sel[0], sel[-1]), raw[sel])
            w, p = best_guess(probs)
            if w >= 0 and p > threshold and w != last:
                out.append(w)
                if accepted_probs is not None:
                    accepted_probs.append(probs)
    return out


def summarize(clips: list[tuple[int, list[int]]]) -> dict:
    n = len(clips)
    right = sum(lab in acc for lab, acc in clips)
    wrong = sum(sum(a != lab for a in acc) for lab, acc in clips)
    words = sum(len(acc) for _, acc in clips)
    return {"right": 100 * right / n, "wrong_per_clip": wrong / n,
            "any_wrong": 100 * sum(any(a != lab for a in acc) for lab, acc in clips) / n,
            "nothing": 100 * sum(not acc for _, acc in clips) / n,
            "precision": 100 * (words - wrong) / words if words else float("nan")}


def print_table(rows: list[tuple[float, dict]]) -> None:
    print(f"{'threshold':>9} {'right':>7} {'wrong/clip':>10} {'any wrong':>9} {'nothing':>8} {'precision':>9}")
    for t, r in rows:
        print(f"{t:>9.2f} {r['right']:>6.1f}% {r['wrong_per_clip']:>10.2f} {r['any_wrong']:>8.1f}% "
              f"{r['nothing']:>7.1f}% {r['precision']:>8.1f}%")


def dataset_clips(split: str, decimate: int) -> list[tuple[str, int, np.ndarray, float]]:
    out = []
    for path in sorted((config.DATA_DIR / split).glob("*.npy")):
        vid, label = path.stem.rsplit("_", 1)
        raw = np.load(path)
        if len(F.trim(raw)) < config.MIN_FRAMES:
            continue
        fps = (check_data.probe(wlasl.video_path(config.VIDEO_DIR, vid)) or (0, 25.0))[1]
        raw, fps = raw[::decimate], fps / decimate
        tail = np.repeat(raw[-1:], round(0.5 * fps), axis=0)
        tail[:, _HANDS] = 0  # hands lowered
        out.append((vid, int(label), np.concatenate([raw, tail]), fps))
    return out


def talking_rates(model: Model, split: str, thresholds: list[float], votes: int, every: int,
                  decimate: int = 1) -> list[tuple[float, float]]:
    """(threshold, accepted words per minute) on the split's talking footage."""
    streams = [(vid, x[::decimate], fps / decimate) for vid, x, fps in talking.load(split)]
    minutes = sum(len(x) / fps for _, x, fps in streams) / 60
    return [(t, sum(len(run_live(model, x, fps, t, votes, every, (vid, decimate), False))
                    for vid, x, fps in streams) / minutes) for t in thresholds]


def video_clips(root: Path, labels: list[str]) -> list[tuple[str, int, np.ndarray, float]]:
    """DIR/<word>/<id>.mp4 -> landmarks (cached as .npy beside the video)."""
    import extract  # MediaPipe; only needed here

    out = []
    for mp4 in sorted(root.glob("*/*.mp4")):
        word = mp4.parent.name
        cache = mp4.with_suffix(".npy")
        fps = (check_data.probe(mp4) or (0, 25.0))[1]
        if not cache.exists():
            inst = wlasl.Instance(mp4.stem, -1, "video", 1, -1, round(fps))
            np.save(cache, extract.extract_clip(mp4, inst))
        out.append((f"{word}/{mp4.stem}", labels.index(word), np.load(cache), fps))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="val")
    ap.add_argument("--videos", type=Path, help="evaluate video files DIR/<word>/<id>.mp4 instead")
    ap.add_argument("--talking", help="evaluate this split of the talking footage instead")
    ap.add_argument("--model", type=Path, default=config.WEB_MODELS_DIR / "slr.onnx")
    ap.add_argument("--votes", type=int, default=config.VOTES)
    ap.add_argument("--every", type=int, default=config.PREDICT_EVERY)
    ap.add_argument("--decimate", type=int, default=1, help="keep every k-th frame")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.4, 0.5, 0.6, 0.7, 0.8])
    ap.add_argument("--json", type=Path, help="also write per-clip accepted words here")
    a = ap.parse_args()

    labels = json.loads(config.LABELS_PATH.read_text())
    model = Model(a.model)
    if a.talking:
        n = len(talking.load(a.talking))
        print(f"talking {a.talking}: {n} videos | model {a.model.name} | decimate {a.decimate}")
        for t, r in talking_rates(model, a.talking, a.thresholds, a.votes, a.every, a.decimate):
            print(f"threshold {t:.2f}: {r:.2f} wrong words per minute")
        return
    if a.videos:
        clips, final = video_clips(a.videos, labels), True
    else:
        clips, final = dataset_clips(a.split, a.decimate), False

    # offline top-1 of the whole clip (with "not a sign" counted as wrong)
    hit = Counter()
    for key, label, raw, _ in clips:
        x = F.prep(raw)
        hit[x is not None and int(model.probs((key, "all"), raw).argmax()) == label] += 1
    src = a.videos or f"{a.split} (decimate {a.decimate})"
    print(f"{src}: {len(clips)} clips | model {a.model.name} ({model.n_out} outputs) | whole-clip "
          f"top-1 {100 * hit[True] / len(clips):.1f}% | window {config.WINDOW_S}s, every {a.every}, "
          f"votes {a.votes}{', final decision at the end' if final else ''}")
    rows, per_clip = [], {}
    for t in a.thresholds:
        res = [(label, run_live(model, raw, fps, t, a.votes, a.every, key, final))
               for key, label, raw, fps in clips]
        rows.append((t, summarize(res)))
        per_clip[t] = {key: [labels[i] for i in acc] for (key, *_), (_, acc) in zip(clips, res)}
    print_table(rows)
    if a.json:
        a.json.write_text(json.dumps(per_clip, indent=1))


if __name__ == "__main__":
    main()
