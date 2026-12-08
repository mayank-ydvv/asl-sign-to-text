# sign-language-recognition

Browser-only real-time ASL word recognizer (WLASL100). Python trains, browser infers. Built in
phases from the original spec; README has results and the full reproduce steps.

## Stack
- ml/: Python 3.11 (uv venv), MediaPipe Tasks 1.3.0, NumPy, PyTorch, ONNX. Pins in `ml/requirements.txt`.
- web/: Vite + TypeScript + plain DOM/Canvas, vitest, npm. tasks-vision 1.3.0, onnxruntime-web (wasm only).

## Commands (from repo root)
- Setup: `uv venv --python 3.11 .venv && uv pip install -r ml/requirements.txt`; `cd web && npm install`
- Tests: `.venv/bin/pytest ml/tests -q`; `cd web && npm test`
- Pipeline: `ml/check_data.py` → `ml/extract.py` → `ml/train.py` → `ml/evaluate.py` → `ml/export_onnx.py`
- Checks: `ml/simulate_live.py [--model M] [--decimate 2] [--videos DIR]` (live rule, every accepted word); `ml/make_e2e_cases.py` + `web/e2e.html` (browser vs Python); `node web/scripts/size-report.mjs`
- Replay: `e2e.html?live=<dir>` runs clips in `web/e2e-data/<dir>/` through the live rule frame by frame (results in `window.__live`); `web/scripts/video-files-console.js` drives the real file input in real time
- Web: `cd web && npm run dev | npm run build` (pre-hooks copy MediaPipe wasm into public/mediapipe/)

## Layout
- `ml/config.py` every constant; `web/src/config.ts` mirrors the contract (test_config.py checks).
- `ml/wlasl.py` JSON loader; `ml/results.md` run log; `ml/reports/` logs, confusion matrices.
- `web/src/` camera, landmarks, ringbuffer, features, model, recognizer, grammar, ui, main; `web/public/sw.js`.
- `web/public/models/` committed .task, slr.onnx, labels.json. `data/`, `*.pt`, `ml/build/` ignored.

## Gotchas
- Python/TS preprocessing must match within 1e-4: regenerate `web/tests/fixtures/parity.json`
  with export_onnx.py after any change to features or the model.
- `resample` uses exact integer round-half-to-even in both languages.
- Sources (camera.ts): webcam or a video file; `stop()` must cancel the pending frame callback. A new source calls `recognizer.restart()`; main.ts drops stale async results via `generation`.
- Vite dev reloads on any `web/` edit, which kills long browser runs: test against `npm run preview`. Chrome pauses muted video in background tabs.
- Feed unmirrored frames to MediaPipe; only the display is mirrored (CSS). Coords: x*W, y*H, z*W.
- MediaPipe handedness "Left" = signer's left on unmirrored frames (measured, 91%).
- index.html CSP `connect-src 'self'` blocks MediaPipe's telemetry POSTs; any new host must be added there.
- Web asset URLs use `import.meta.env.BASE_URL`. Bump `CACHE` in sw.js when models change.
- slr.onnx stores weights as fp16 + Cast (export picks the smallest variant within 1 pp of fp32).
- mediapipe pulls `opencv-contrib-python`, so `opencv-python` is not pinned.
- Results rows in results.md get `-dirty` if tracked files (other than results.md) differ from HEAD.
- Model output 100 (`NONE_CLASS`) = "not a sign" (votes for nothing, `bestGuess`): negatives from
  `ml/negatives.py` + talking footage (`ml/talking.py fetch|extract`, `--talk-share`). They must match
  signs in length/distinct frames, or low-FPS signs read as "not a sign" (`simulate_live.py --decimate 2`).
- Commit after each finished step (user preference); never push or deploy without asking.
