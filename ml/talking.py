"""Talking/gesturing footage (people talking to a camera, no signing) for the "not a sign" output.

ml/talking_videos.tsv lists the YouTube ids, the section used (seconds) and the split. Splits are by
video (one video per channel), so no speaker is in two splits. Only landmarks are kept.
  python ml/talking.py fetch     download the sections to data/talking_videos/ (uses `uvx yt-dlp`)
  python ml/talking.py extract   landmarks -> data/talking/<id>.npz (x, fps), then delete each video
"""
import argparse
import os
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import config

LIST_PATH = config.ML_DIR / "talking_videos.tsv"
VIDEO_DIR = config.DATA_DIR / "talking_videos"
OUT_DIR = config.DATA_DIR / "talking"


def read_list() -> list[tuple[str, int, int, str]]:
    """(id, start_s, end_s, split) rows."""
    rows = []
    for line in LIST_PATH.read_text().splitlines()[1:]:
        vid, start, end, split = line.split("\t")
        rows.append((vid, int(start), int(end), split))
    return rows


def load(split: str) -> list[tuple[str, np.ndarray, float]]:
    """(id, raw landmarks (F, 49, 3), fps) for the split's extracted videos."""
    out = []
    for vid, _, _, s in read_list():
        path = OUT_DIR / f"{vid}.npz"
        if s == split and path.exists():
            z = np.load(path)
            out.append((vid, z["x"], float(z["fps"])))
    return out


def fetch() -> None:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    for vid, start, end, _ in read_list():
        if (VIDEO_DIR / f"{vid}.mp4").exists() or (OUT_DIR / f"{vid}.npz").exists():
            continue
        subprocess.run(["uvx", "yt-dlp", f"https://www.youtube.com/watch?v={vid}", "-q", "--no-warnings",
                        "-f", "bv*[height<=480][ext=mp4]/b[height<=480][ext=mp4]", "--no-playlist",
                        "--download-sections", f"*{start}-{end}", "--force-keyframes-at-cuts",
                        "-o", str(VIDEO_DIR / "%(id)s.%(ext)s")], check=False)


def _extract(mp4: Path) -> str:
    import check_data
    import extract
    import wlasl

    fps = (check_data.probe(mp4) or (0, 30.0))[1]
    x = extract.extract_clip(mp4, wlasl.Instance(mp4.stem, -1, "talking", 1, -1, round(fps)))
    tmp = OUT_DIR / f"{mp4.stem}.tmp.npz"
    np.savez_compressed(tmp, x=x, fps=fps)
    os.replace(tmp, OUT_DIR / f"{mp4.stem}.npz")
    mp4.unlink()
    return f"{mp4.stem}: {len(x)} frames at {fps:.1f} fps"


def extract_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    videos = sorted(VIDEO_DIR.glob("*.mp4"))
    with Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        for msg in pool.imap_unordered(_extract, videos):
            print(msg, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["fetch", "extract"])
    a = ap.parse_args()
    fetch() if a.command == "fetch" else extract_all()


if __name__ == "__main__":
    main()
