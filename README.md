# Sign Language Recognition (WLASL100, in the browser)

Real-time American Sign Language word recognition from a webcam. MediaPipe extracts hand and
body landmarks, a small Conv1D + BiGRU model classifies the sign, and the word appears on screen.
Everything runs in the browser: no video, landmark or result leaves the device.

**Status:** Phase 0 (scaffold). The full README (demo, results, reproduction) comes in Phase 8.

## Install

Python 3.11 with [uv](https://docs.astral.sh/uv/), Node 22.12+ (tested on Node 24).

```bash
uv venv --python 3.11 .venv
uv pip install -r ml/requirements.txt
cd web && npm install
```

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
