# Sign Language Recognition (WLASL100, in the browser)

Real-time American Sign Language word recognition from a webcam. MediaPipe extracts hand and
body landmarks, a small Conv1D + BiGRU model classifies the sign, and the word appears on screen.
Everything runs in the browser: no video, landmark or result leaves the device.

**Status:** Phase 1 (data check). The full README (demo, results, reproduction) comes in Phase 8.

## Install

Python 3.11 with [uv](https://docs.astral.sh/uv/), Node 22.12+ (tested on Node 24).

```bash
uv venv --python 3.11 .venv
uv pip install -r ml/requirements.txt
cd web && npm install
```

## Data

The dataset is downloaded by hand and never committed. WLASL100 is the first 100 glosses of
`WLASL_v0.3.json` (2,038 instances: 1,442 train / 338 val / 258 test).

1. Videos: the Kaggle mirror [risangbaskoro/wlasl-processed](https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed)
   (about 5 GB). It holds `videos/{video_id}.mp4` plus a copy of `WLASL_v0.3.json`. Many of the
   original YouTube links are dead, so the official downloader in the
   [WLASL repo](https://github.com/dxli94/WLASL) recovers fewer videos.
2. JSON: [`start_kit/WLASL_v0.3.json`](https://github.com/dxli94/WLASL/blob/master/start_kit/WLASL_v0.3.json)
   (also inside the Kaggle archive).
3. Unzip so you have `data/wlasl/WLASL_v0.3.json` and `data/wlasl/videos/*.mp4`, or point
   `WLASL_DIR` at the unzipped folder.
4. Check it:

```bash
.venv/bin/python ml/check_data.py
```

This prints videos found per split and whether the videos are already trimmed per instance
(which sets `USE_FRAME_RANGE` in `ml/config.py`).

**Findings (Kaggle mirror, downloaded 2026-12-04):** 1,013 of 2,038 WLASL100 instances have a
video (train 748/1,442, val 165/338, test 100/258). None are unreadable. The mirror is missing all
135 YouTube-sourced instances that carry a frame range. Every present video spans its whole
instance (`frame_start=1, frame_end=-1`), and WLASL's `preprocess.py` trims YouTube sources
before saving `videos/{video_id}.mp4`, so `USE_FRAME_RANGE = False`.

## Run

```bash
.venv/bin/pytest ml/tests -q      # Python tests
cd web && npm test                # web tests
cd web && npm run dev             # dev server at http://localhost:5173
```

The camera needs HTTPS or `localhost`.

## Layout

- `ml/` — landmark extraction, preprocessing, training, evaluation and ONNX export (Python).
- `web/` — the browser app (Vite + TypeScript, no framework).
