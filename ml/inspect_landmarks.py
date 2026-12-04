"""Visual and numeric checks of extracted landmarks.

  python ml/inspect_landmarks.py VIDEO_ID [...]   draw the stored 49 points on 3 frames -> PNGs
  python ml/inspect_landmarks.py --handedness N   compare MediaPipe handedness labels with the
                                                  pose-based slot on N videos

PNG colours: signer's LEFT hand green, RIGHT hand magenta, pose/arms yellow. For an unmirrored
frontal video the signer's left hand appears on the image's right.
"""
import argparse
from collections import Counter

import cv2
import numpy as np

import config
import extract
import features
import wlasl

OUT_DIR = config.REPORTS_DIR / "inspect"
GREEN, MAGENTA, YELLOW = (0, 200, 0), (200, 0, 200), (0, 220, 255)  # BGR
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
              (17, 18), (18, 19), (19, 20)]
ARM_EDGES = [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6)]  # rows in the 49-point layout


def instance(video_id: str) -> wlasl.Instance:
    _, instances = wlasl.load(config.JSON_PATH, config.N_CLASSES)
    return next(i for i in instances if i.video_id == video_id)


def draw(img: np.ndarray, pts: np.ndarray) -> None:
    def line(a, b, color):
        if pts[a].any() and pts[b].any():
            cv2.line(img, tuple(map(int, pts[a, :2])), tuple(map(int, pts[b, :2])), color, 2)

    for a, b in ARM_EDGES:
        line(a, b, YELLOW)
    for base, color, tag in ((7, GREEN, "L"), (28, MAGENTA, "R")):
        for a, b in HAND_EDGES:
            line(base + a, base + b, color)
        if pts[base].any():
            x, y = map(int, pts[base, :2])
            cv2.putText(img, tag, (x + 6, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    for p in pts[: config.N_POSE]:
        if p.any():
            cv2.circle(img, tuple(map(int, p[:2])), 4, YELLOW, -1)


def inspect(video_id: str) -> list[str]:
    inst = instance(video_id)
    raw = np.load(extract.out_path(inst))
    has_hand = np.flatnonzero(np.any(raw[:, 7:] != 0, axis=(1, 2)))
    if has_hand.size == 0:
        return []
    picks = has_hand[np.round(np.linspace(0, has_hand.size - 1, 3)).astype(int)]
    offset = inst.frame_start - 1 if config.USE_FRAME_RANGE else 0
    cap = cv2.VideoCapture(str(wlasl.video_path(config.VIDEO_DIR, video_id)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for k in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k) + offset)
        ok, img = cap.read()
        if not ok:
            continue
        draw(img, raw[k])
        path = OUT_DIR / f"{video_id}_f{k:03d}.png"
        cv2.imwrite(str(path), img)
        written.append(str(path))
    cap.release()
    return written


def handedness_check(n_videos: int) -> None:
    """Count (MediaPipe label, pose-assigned slot) pairs over frames that have a pose."""
    _, instances = wlasl.load(config.JSON_PATH, config.N_CLASSES)
    present = [i for i in instances if wlasl.video_path(config.VIDEO_DIR, i.video_id).is_file()]
    pairs = Counter()
    for inst in present[:n_videos]:
        with extract.Detector() as det:
            for rgb, ts, w, h in extract.frames(wlasl.video_path(config.VIDEO_DIR, inst.video_id), inst):
                pose, hands, labels = det.detect(rgb, ts)
                if pose is None or not hands:
                    continue
                arr = features.to_array(pose, hands, labels, w, h)
                wrists = np.array([hd[0, :2] * [w, h] for hd in hands])
                slots = features.assign_hands(wrists, arr[[5, 6], :2], labels, wrists[:, 0])
                pairs.update((lb, "LEFT" if s == features.LEFT else "RIGHT") for lb, s in zip(labels, slots))
    print(f"(MediaPipe label, pose-based signer slot) over {n_videos} videos:")
    for (lb, slot), n in sorted(pairs.items()):
        print(f"  {lb:<6} -> {slot:<5} {n}")
    agree = {lb: pairs[(lb, "LEFT")] / max(1, pairs[(lb, "LEFT")] + pairs[(lb, "RIGHT")])
             for lb in ("Left", "Right")}
    best = max(agree, key=agree.get)
    print(f"Label meaning the signer's LEFT hand: '{best}' ({agree[best]:.1%} of its hands)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video_ids", nargs="*")
    ap.add_argument("--handedness", type=int, metavar="N")
    a = ap.parse_args()
    if a.handedness:
        handedness_check(a.handedness)
    for vid in a.video_ids:
        for p in inspect(vid):
            print(p)


if __name__ == "__main__":
    main()
