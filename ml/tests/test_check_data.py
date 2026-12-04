import json
from collections import Counter

import cv2
import numpy as np

import check_data
import wlasl


def write_video(path, frames, fps=25):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (32, 32))
    for _ in range(frames):
        w.write(np.zeros((32, 32, 3), np.uint8))
    w.release()


def inst(vid, start, end, split="train"):
    return {"video_id": vid, "split": split, "frame_start": start, "frame_end": end, "fps": 25}


def make_dataset(tmp_path, videos):
    """Two glosses; videos = {video_id: frame_count} written to disk."""
    entries = [
        {"gloss": "book", "instances": [inst("a", 1, -1), inst("b", 51, 100, "val"), inst("c", 1, -1, "test")]},
        {"gloss": "drink", "instances": [inst("d", 101, 150), inst("e", 1, -1, "val")]},
        {"gloss": "extra", "instances": [inst("z", 1, -1)]},  # beyond n_classes
    ]
    jp = tmp_path / "wlasl.json"
    jp.write_text(json.dumps(entries))
    vdir = tmp_path / "videos"
    vdir.mkdir()
    for vid, n in videos.items():
        write_video(vdir / f"{vid}.mp4", n)
    return jp, vdir


def test_load_takes_first_n_glosses(tmp_path):
    jp, _ = make_dataset(tmp_path, {})
    glosses, instances = wlasl.load(jp, 2)
    assert glosses == ["book", "drink"]
    assert [i.video_id for i in instances] == ["a", "b", "c", "d", "e"]
    assert [i.label for i in instances] == [0, 0, 0, 1, 1]


def test_trim_verdict():
    i = wlasl.Instance("x", 0, "train", 51, 100, 25)  # 50-frame clip ending at frame 100
    assert check_data.trim_verdict(i, 50, 25) == "trimmed"
    assert check_data.trim_verdict(i, 60, 30) == "trimmed"  # same 2 s at a different fps
    assert check_data.trim_verdict(i, 125, 25) == "untrimmed"
    assert check_data.trim_verdict(i, 120, 30) == "untrimmed"
    assert check_data.trim_verdict(i, 20, 25) == "unclear"
    assert check_data.trim_verdict(wlasl.Instance("y", 0, "train", 1, -1, 25), 50, 25) is None


def test_decide():
    assert check_data.decide(Counter()) is None
    assert check_data.decide(Counter(trimmed=5, untrimmed=1)) is False
    assert check_data.decide(Counter(trimmed=1, untrimmed=5)) is True


def test_check_counts_and_trimmed_finding(tmp_path, monkeypatch):
    monkeypatch.setattr(check_data.config, "N_CLASSES", 2)
    jp, vdir = make_dataset(tmp_path, {"a": 30, "b": 50, "d": 50})  # c, e missing
    (vdir / "e.mp4").write_bytes(b"not a video")
    r = check_data.check(jp, vdir, workers=2)
    c = r["counts"]
    assert (c["train"]["total"], c["train"]["ok"]) == (2, 2)
    assert (c["val"]["ok"], c["val"]["unreadable"]) == (1, 1)
    assert (c["test"]["ok"], c["test"]["missing"]) == (0, 1)
    assert r["verdicts"] == Counter(trimmed=2)
    assert r["ranged"] == 2
    assert r["use_frame_range"] is False


def test_check_untrimmed_finding(tmp_path, monkeypatch):
    monkeypatch.setattr(check_data.config, "N_CLASSES", 2)
    jp, vdir = make_dataset(tmp_path, {"b": 120, "d": 175})
    r = check_data.check(jp, vdir, workers=2)
    assert r["verdicts"] == Counter(untrimmed=2)
    assert r["use_frame_range"] is True
