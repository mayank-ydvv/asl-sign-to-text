"""Videos -> data/{split}/{video_id}_{label}.npy, raw (F, 49, 3) float32 landmarks.

MediaPipe Tasks PoseLandmarker (lite) + HandLandmarker (2 hands) in VIDEO mode, a fresh pair per
video. Parallel across cores, resumable (existing outputs are skipped), atomic writes.
Missing or unreadable videos are listed in data/missing.txt.

Usage: python ml/extract.py [--limit N] [--workers N]
"""
import argparse
import json
import os
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from tqdm import tqdm

import config
import features
import wlasl


class Detector:
    """Pose + hand landmarkers in VIDEO mode. Use as a context manager, one per video."""

    def __enter__(self):
        mode = vision.RunningMode.VIDEO
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(config.POSE_MODEL_PATH)),
            running_mode=mode, num_poses=1))
        self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(config.HAND_MODEL_PATH)),
            running_mode=mode, num_hands=2))
        return self

    def __exit__(self, *exc):
        self.pose.close()
        self.hand.close()

    def detect(self, rgb: np.ndarray, ts_ms: int):
        """-> (pose (33, 3) or None, list of (21, 3) hands, list of handedness labels)."""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        p = self.pose.detect_for_video(image, ts_ms)
        h = self.hand.detect_for_video(image, ts_ms)
        pose = np.array([[l.x, l.y, l.z] for l in p.pose_landmarks[0]]) if p.pose_landmarks else None
        hands = [np.array([[l.x, l.y, l.z] for l in lms]) for lms in h.hand_landmarks]
        labels = [c[0].category_name for c in h.handedness]
        return pose, hands, labels


def frames(path: Path, inst: wlasl.Instance):
    """Yield (rgb, timestamp_ms, w, h) for the instance's frames, unmirrored."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or inst.fps
    first = inst.frame_start - 1 if config.USE_FRAME_RANGE else 0
    last = inst.frame_end - 1 if config.USE_FRAME_RANGE and inst.frame_end != -1 else None
    i, prev_ts = 0, -1
    try:
        while last is None or i <= last:
            ok, bgr = cap.read()
            if not ok:
                break
            if i >= first:
                ts = max(round(i * 1000 / fps), prev_ts + 1)  # strictly increasing
                prev_ts = ts
                yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), ts, bgr.shape[1], bgr.shape[0]
            i += 1
    finally:
        cap.release()


def extract_clip(path: Path, inst: wlasl.Instance) -> np.ndarray:
    with Detector() as det:
        rows = [features.to_array(*det.detect(rgb, ts), w, h) for rgb, ts, w, h in frames(path, inst)]
    return np.stack(rows) if rows else np.zeros((0, config.N_POINTS, 3), np.float32)


def out_path(inst: wlasl.Instance) -> Path:
    return config.DATA_DIR / inst.split / f"{inst.video_id}_{inst.label}.npy"


def work(inst: wlasl.Instance) -> tuple[wlasl.Instance, str, int]:
    dst = out_path(inst)
    if dst.exists():
        return inst, "skipped", 0
    try:
        arr = extract_clip(wlasl.video_path(config.VIDEO_DIR, inst.video_id), inst)
    except Exception as e:  # a corrupt video must not kill the pool
        return inst, f"failed: {e}", 0
    if len(arr) == 0:
        return inst, "unreadable", 0
    tmp = dst.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, dst)
    return inst, "done", len(arr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, help="only the first N available videos (quick test)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()

    glosses, instances = wlasl.load(config.JSON_PATH, config.N_CLASSES)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.LABELS_PATH.write_text(json.dumps(glosses))
    for split in ("train", "val", "test"):
        (config.DATA_DIR / split).mkdir(exist_ok=True)

    present = [i for i in instances if wlasl.video_path(config.VIDEO_DIR, i.video_id).is_file()]
    have = set(present)
    bad = [(i, "missing") for i in instances if i not in have]
    jobs = present[: a.limit] if a.limit else present

    t0, status, n_frames = time.time(), Counter(), 0
    with Pool(a.workers) as pool:
        for inst, st, n in tqdm(pool.imap_unordered(work, jobs, chunksize=4), total=len(jobs)):
            status[st.split(":")[0]] += 1
            n_frames += n
            if st not in ("done", "skipped"):
                bad.append((inst, st))

    config.MISSING_PATH.write_text("".join(f"{i.video_id}\t{i.split}\t{st}\n" for i, st in bad))
    dt = time.time() - t0
    print(f"{dict(status)} | {n_frames} frames in {dt:.0f}s ({n_frames / max(dt, 1e-9):.0f} fps)")
    print(f"missing/unreadable: {len(bad)} (listed in {config.MISSING_PATH})")


if __name__ == "__main__":
    main()
