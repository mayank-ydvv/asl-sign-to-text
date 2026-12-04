# sign-language-recognition

Browser-only real-time ASL word recognizer (WLASL100). Python trains, browser infers. The full
spec lives in the original build prompt; phases are built one at a time and stop for review.

## Stack
- ml/: Python 3.11 (uv venv), MediaPipe Tasks, NumPy, PyTorch, ONNX. Pins in `ml/requirements.txt`.
- web/: Vite + TypeScript + plain DOM/Canvas, vitest, npm. No frameworks, no backend.

## Commands (from repo root)
- Setup: `uv venv --python 3.11 .venv && uv pip install -r ml/requirements.txt`; `cd web && npm install`
- Python tests: `.venv/bin/pytest ml/tests -q`
- Web: `cd web && npm test | npm run dev | npm run build`

## Layout
- `ml/config.py` — every constant; `web/src/config.ts` mirrors the contract part.
- `ml/wlasl.py` reads WLASL_v0.3.json (first 100 glosses); `ml/check_data.py` reports videos per split + trim finding.
- Dataset: `data/wlasl/{WLASL_v0.3.json,videos/}` or `WLASL_DIR`. Data check: `.venv/bin/python ml/check_data.py`.
- `ml/*.py` — features, extract, inspect_landmarks, model, train, evaluate, export_onnx.
- `web/src/*.ts` — camera, landmarks, ringbuffer, features, model, recognizer, ui, main.
- `web/public/models/` — committed .task, slr.onnx, labels.json. `data/` is git-ignored.

## Gotchas
- Python and TS preprocessing must match within 1e-4 (parity fixtures in web/tests/fixtures).
  Changing a constant means changing both config files; test_config.py checks they agree.
- `resample` uses round-half-to-even (np.round); TS implements it explicitly.
- Feed unmirrored frames to MediaPipe; mirror only the display (CSS).
- Coords are pixel-proportional: x*W, y*H, z*W. Missing parts are all zeros.
- Web asset URLs use `import.meta.env.BASE_URL`, never root-absolute `/models/`.
- mediapipe pulls `opencv-contrib-python`, so `opencv-python` is not pinned (avoids two cv2 wheels).
- Python 3.11 and npm come from the spec (workspace default is 3.12+/pnpm).
- ml scripts use flat imports (`import config`); `ml/conftest.py` adds ml/ to sys.path for pytest.
