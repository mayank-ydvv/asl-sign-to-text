"""Report how many WLASL100 instances have a video per split, and whether videos are pre-trimmed.

A video is pre-trimmed if it holds only its instance's frames (frame_start..frame_end) rather than
the whole source video. Only instances with frame_start > 1 and a fixed frame_end can tell the two
apart, so the finding is based on those. Durations are compared (not frame counts) because the
converted mp4 may have a different fps from the JSON's.

Usage: python ml/check_data.py [--json PATH] [--videos DIR] [--workers N]
"""
import argparse
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

import config
import wlasl

SPLITS = ("train", "val", "test")
DOWNLOAD_HELP = """\
WLASL data not found. Download it yourself (see README "Data"):
  JSON:   https://github.com/dxli94/WLASL/blob/master/start_kit/WLASL_v0.3.json
  Videos: https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed  (videos/{video_id}.mp4)
Put them at data/wlasl/WLASL_v0.3.json and data/wlasl/videos/, or set WLASL_DIR."""


def probe(path: Path) -> tuple[int, float] | None:
    """(frame_count, fps) from container metadata, or None if missing/unreadable."""
    if not path.is_file():
        return None
    cap = cv2.VideoCapture(str(path))
    try:
        n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    return (n, fps) if n > 0 and fps > 0 else None


def trim_verdict(inst: wlasl.Instance, frames: int, fps: float) -> str | None:
    """'trimmed', 'untrimmed', 'unclear', or None if this instance can't tell."""
    if inst.frame_start <= 1 or inst.frame_end == -1:
        return None
    dur = frames / fps
    clip = (inst.frame_end - inst.frame_start + 1) / inst.fps
    tol = max(0.2, 0.1 * clip)
    if abs(dur - clip) <= tol:
        return "trimmed"
    if dur >= inst.frame_end / inst.fps - tol:
        return "untrimmed"
    return "unclear"


def decide(verdicts: Counter) -> bool | None:
    """USE_FRAME_RANGE: False if videos are trimmed, True if not, None if no evidence."""
    t, u = verdicts["trimmed"], verdicts["untrimmed"]
    if t + u == 0:
        return None
    return u > t


def check(json_path: Path, video_dir: Path, workers: int) -> dict:
    _, instances = wlasl.load(json_path, config.N_CLASSES)
    with ThreadPoolExecutor(workers) as pool:
        probes = list(pool.map(lambda i: probe(wlasl.video_path(video_dir, i.video_id)), instances))

    counts = {s: Counter() for s in SPLITS}
    verdicts = Counter()
    ranged = 0  # present videos whose instance range is not the whole video
    for inst, p in zip(instances, probes):
        c = counts[inst.split]
        c["total"] += 1
        path = wlasl.video_path(video_dir, inst.video_id)
        c["ok" if p else ("unreadable" if path.exists() else "missing")] += 1
        if p and (inst.frame_start > 1 or inst.frame_end != -1):
            ranged += 1
        if p and (v := trim_verdict(inst, *p)):
            verdicts[v] += 1
    return {"counts": counts, "verdicts": verdicts, "ranged": ranged,
            "use_frame_range": decide(verdicts)}


def report(r: dict) -> None:
    print(f"{'split':<7}{'total':>7}{'video':>7}{'missing':>9}{'unreadable':>12}")
    tot = Counter()
    for s in SPLITS:
        c = r["counts"][s]
        tot.update(c)
        print(f"{s:<7}{c['total']:>7}{c['ok']:>7}{c['missing']:>9}{c['unreadable']:>12}")
    print(f"{'all':<7}{tot['total']:>7}{tot['ok']:>7}{tot['missing']:>9}{tot['unreadable']:>12}")

    v = r["verdicts"]
    print(f"\nTrim check on {sum(v.values())} instances with frame_start > 1 and a fixed frame_end:")
    print(f"  trimmed {v['trimmed']}, untrimmed {v['untrimmed']}, unclear {v['unclear']}")
    match r["use_frame_range"]:
        case None if r["ranged"] == 0:
            print("Finding: every present video's range is the whole video (start=1, end=-1),\n"
                  "so USE_FRAME_RANGE has no effect on this data.")
        case None:
            print("Finding: no usable instances; cannot decide.")
        case False:
            print("Finding: videos are pre-trimmed per instance -> USE_FRAME_RANGE = False")
        case True:
            print("Finding: videos are full source videos -> USE_FRAME_RANGE = True")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path, default=config.JSON_PATH)
    ap.add_argument("--videos", type=Path, default=config.VIDEO_DIR)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    if not a.json.is_file() or not a.videos.is_dir():
        raise SystemExit(DOWNLOAD_HELP)
    report(check(a.json, a.videos, a.workers))


if __name__ == "__main__":
    main()
