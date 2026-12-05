# Sign Language Recognition (WLASL100, in the browser)

Real-time American Sign Language word recognition from a webcam. MediaPipe extracts hand and
body landmarks, a small Conv1D + BiGRU model classifies the sign, and the word appears on screen.
Everything runs in the browser: no video, landmark or result leaves the device.

**Status:** Phases 0–2 done (scaffold, data check, landmarks); later phases in progress. The full README (demo, results, reproduction) comes in Phase 8.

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

## Landmarks

```bash
.venv/bin/python ml/extract.py --limit 10            # quick test
.venv/bin/python ml/extract.py                       # all videos (resumable)
.venv/bin/python ml/inspect_landmarks.py 07068 17710 # overlay PNGs -> ml/reports/inspect/
.venv/bin/python ml/inspect_landmarks.py --handedness 10
```

**Findings:** 1,013 clips extracted (train 748, val 165, test 100), 65,896 frames, 19–195
frames per clip (median 65). 289 s for 65k frames on a 10-core Apple M4 (226 frames/s). The pose
is found in 99.7% of frames; one clip has fewer than 4 hand frames and is dropped in training.
Overlays confirm the left/right assignment. On these unmirrored videos MediaPipe's handedness
label `"Left"` is the signer's left hand (91% agreement with the pose wrists), so
`HANDEDNESS_LEFT_LABEL = "Left"` (only used when no pose is found).

## Train, evaluate, export

```bash
.venv/bin/python ml/train.py --no-aug --classes 10 --epochs 60 --tag overfit-10cls --out ml/checkpoints/overfit10.pt
.venv/bin/python ml/train.py --tag main      # -> ml/model.pt, appends to ml/results.md
.venv/bin/python ml/evaluate.py              # -> ml/reports/
bash ml/run_ablations.sh                     # Phase 4 ablations
.venv/bin/python ml/export_onnx.py           # -> web/public/models/slr.onnx, labels.json, parity fixtures
```

Results so far (main model, 747 train clips): val 72.7 / 88.5, test 70.0 / 86.0 top-1 / top-5.
Ablations are in `ml/results.md`. The shipped `slr.onnx` stores its weights as float16 with a Cast
back to float32 (2.87 MB instead of 5.72 MB, same test accuracy). Dynamic int8 can't quantize the
GRU, so it only saved 7%.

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
