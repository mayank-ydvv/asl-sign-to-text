import cv2
import numpy as np

import config
import extract
import wlasl


def make_video(path, n, fps=25):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (32, 24))
    for i in range(n):
        w.write(np.full((24, 32, 3), i, np.uint8))
    w.release()


def test_frames_whole_video_with_increasing_timestamps(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USE_FRAME_RANGE", False)
    make_video(tmp_path / "v.mp4", 12)
    out = list(extract.frames(tmp_path / "v.mp4", wlasl.Instance("v", 0, "train", 3, 8, 25)))
    assert len(out) == 12
    ts = [t for _, t, _, _ in out]
    assert ts[0] == 0 and all(b > a for a, b in zip(ts, ts[1:])) and ts[1] == 40
    assert out[0][2:] == (32, 24) and out[0][0].shape == (24, 32, 3)


def test_frames_honours_range_when_enabled(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USE_FRAME_RANGE", True)
    make_video(tmp_path / "v.mp4", 12)
    inst = wlasl.Instance("v", 0, "train", 3, 8, 25)  # 1-based inclusive -> 6 frames
    assert len(list(extract.frames(tmp_path / "v.mp4", inst))) == 6
    inst = wlasl.Instance("v", 0, "train", 3, -1, 25)
    assert len(list(extract.frames(tmp_path / "v.mp4", inst))) == 10


def test_out_path():
    p = extract.out_path(wlasl.Instance("01234", 7, "val", 1, -1, 25))
    assert p == config.DATA_DIR / "val" / "01234_7.npy"
