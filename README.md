# Sign → Text: real-time ASL recognition in the browser

Sign an American Sign Language word in front of your webcam and see it appear as text, live,
with no server: landmark detection and the sign classifier both run on your device.

**Live demo:** https://mayank-ydvv.github.io/asl-sign-to-text/ (needs a webcam; tested in Chrome only)

![Demo GIF placeholder: record a short clip of signing three words](docs/demo.gif)

## How it works

```
OFFLINE (Python, run once)
WLASL100 videos ──► extract.py (MediaPipe Tasks, parallel) ──► data/{train,val,test}/*.npy (F,49,3)
     ──► train.py (preprocess + augment, Conv1D+BiGRU, PyTorch) ──► model.pt
     ──► export_onnx.py ──► slr.onnx + labels.json + parity fixtures

LIVE (browser, every frame)
webcam ──► landmarks.ts (tasks-vision) ──► ring buffer (last 1.6 s)
     ──► features.ts (same preprocessing as Python) ──► model.ts (onnxruntime-web)
     ──► recognizer.ts (threshold + voting) ──► ui.ts (text, top-3, speech)
```

1. **Landmarks.** MediaPipe's Pose (lite) and Hand landmarkers give 49 points per frame: nose,
   shoulders, elbows, wrists and 21 points per hand. Hands are matched to the pose wrists, so left
   and right stay consistent.
2. **Features.** A clip is trimmed to the frames that contain hands, centred on the shoulders,
   scaled by shoulder width, and resampled to 32 steps. Each step has 147 positions plus 147 velocities.
3. **Model.** Linear → Conv1D (residual) → 2-layer bidirectional GRU → mean+max pooling → 100 classes
   (1.43 M parameters).
4. **Practice mode** (`#/practice`): the app shows a random word, grades the next sign you make
   (pass/fail plus the model's confidence for the target word) and keeps a streak.
5. **Live recognition.** Every 4th frame the last 1.6 s is classified. A word is accepted when 3
   predictions in a row agree above 60% confidence. The same word repeats only after the hands
   leave the frame.
6. **Video files.** Instead of the webcam you can open (or drop) a video of someone signing. It plays
   once in real time through the same pipeline, shown unmirrored, and the last sign is decided
   when the video ends.

Python and TypeScript preprocessing are tested to match within 1e-4 on 22 recorded clips.

## Results

All numbers come from the commands in [Reproduce](#reproduce). Logs are in `ml/reports/` and the
table of runs is in `ml/results.md`.

| | top-1 | top-5 |
|---|---|---|
| validation (165 clips) | 72.7% | 88.5% |
| test (100 clips) | 70.0% | 86.0% |

Ablations (mean of 2 seeds, val top-1): main 72.1, no velocity 70.6, no mirror augmentation 70.3,
hidden 128 70.3, hidden 256 70.9. All within the noise of a 165-clip validation set.

| item | measured |
|---|---|
| model file (`slr.onnx`, fp16 weights) | 2.87 MB (fp32: 5.72 MB, same accuracy) |
| landmark extraction, 65,896 frames | 289 s on a 10-core Apple M4 |
| training epoch | 0.8 s (Apple M4, MPS) |
| `prep()` in browser | ≤ 0.4 ms (timer resolution 0.1 ms) |
| model inference in browser (wasm) | 2.2–2.4 ms |
| landmark detection in browser (pose + hands, M4) | 24–47 ms per frame (GPU), 27–48 ms (CPU) |
| first-load download (gzip) | 21.7 MB (46.9 MB uncompressed), then cached |
| browser vs Python, first 10 test videos | same top-1 on 9/10 (GPU delegate), 7/10 (CPU) |

Browser rows come from `python ml/make_e2e_cases.py` then `web/e2e.html` on the dev server (decodes
each video frame by frame in Chrome and runs the app's landmarks → prep → model path); the size row
from `npm run build && node scripts/size-report.mjs` (`e2e.html?delegate=CPU` forces the CPU path;
one run each). On one clip the browser's hand detector finds no hands with either delegate, where
Python found them in 29 of 85 frames. With the CPU delegate two more clips change top-1; on both,
Python's top-1 probability is low (0.08 and 0.43, below the 0.6 threshold), and in both the browser
picked the true label (n = 2). On the other clips the number of frames with hands differs by at most 2.

On 38 single-sign ASL lesson clips from YouTube (other signers, cameras and lighting than WLASL),
replayed through the browser app, the right word was added for 27 (71%) and 71% of all added words
were right. On sentences and multi-sign clips it does much worse (2 of 12): it has no "not a sign"
class, so talking and gesturing between signs produce extra words. Details in `ml/results.md`.

Live rule replayed on the 165 val clips (`ml/simulate_live.py`, default threshold 0.6 and 3 votes):
the first accepted word is right on 47.3% of clips, wrong on 11.5%, and 41.2% give nothing, so 80%
of first accepted words are right. Later words on the same clip are not counted.
Lower thresholds accept more words and more mistakes; see `ml/results.md` for the full table.

Live webcam FPS has not been measured yet. The CPU-delegate landmark timings above alone would
allow about 20–35 FPS on an M4; the app tries the GPU delegate first.

## Reproduce

Requirements: Python 3.11 with [uv](https://docs.astral.sh/uv/), Node 22.12+ (tested on Node 24).

```bash
uv venv --python 3.11 .venv
uv pip install -r ml/requirements.txt
cd web && npm install && cd ..
```

### 1. Data

The dataset is downloaded by hand and never committed. WLASL100 is the first 100 glosses of
`WLASL_v0.3.json` (2,038 instances).

- Videos: the Kaggle mirror [risangbaskoro/wlasl-processed](https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed)
  (about 5 GB) with `videos/{video_id}.mp4` and `WLASL_v0.3.json`.
- Put them at `data/wlasl/WLASL_v0.3.json` and `data/wlasl/videos/`, or set `WLASL_DIR`.

```bash
.venv/bin/python ml/check_data.py
```

The mirror has 1,013 of the 2,038 WLASL100 videos (train 748, val 165, test 100). All of them are
already trimmed per instance, so `USE_FRAME_RANGE = False`.

### 2. Landmarks

```bash
.venv/bin/python ml/extract.py --limit 10             # quick test
.venv/bin/python ml/extract.py                        # all videos (parallel, resumable)
.venv/bin/python ml/inspect_landmarks.py 07068 17710  # overlay PNGs -> ml/reports/inspect/
.venv/bin/python ml/inspect_landmarks.py --handedness 10
```

### 3. Train, evaluate, export

```bash
.venv/bin/python ml/train.py --no-aug --classes 10 --epochs 60 --tag overfit-10cls --out ml/checkpoints/overfit10.pt
.venv/bin/python ml/train.py --tag main               # -> ml/model.pt, row in ml/results.md
.venv/bin/python ml/evaluate.py                       # confusion matrix etc. -> ml/reports/
bash ml/run_ablations.sh                              # ablations (~20 min)
.venv/bin/python ml/export_onnx.py                    # -> web/public/models/, parity fixtures
```

### 4. Web app

```bash
.venv/bin/pytest ml/tests -q
cd web
npm test
npm run dev        # http://localhost:5173  (?debug=1 shows timings)
npm run build      # -> web/dist
```

The camera needs HTTPS or `localhost`.

## Deploy

`.github/workflows/deploy.yml` runs the Python and web tests, builds `web/` with the repository
name as base path and deploys `web/dist` to GitHub Pages on every push to `main`. One-time setup:
push the repo to GitHub, then Settings → Pages → Source: **GitHub Actions**.

## Privacy

Video frames, landmarks and results never leave the browser. The only network traffic is
downloading the app and its model files, which the service worker caches for later visits.
MediaPipe's web library sends usage logs to `odml.pa.googleapis.com`; the page's
Content-Security-Policy (`connect-src 'self'`) blocks them, so the console shows a CSP error for
each one. The logs appear once detection runs: checked on the dev server's e2e page (20 log requests
without the policy, all blocked with it). The production preview was only checked at load (11
requests, all same-origin), not with the camera running.

## Limitations

- 100 words, signed one at a time; no continuous signing or grammar.
- No facial expressions or mouth shapes, which carry meaning in ASL.
- Trained on 747 clips (half of WLASL100 is missing from the public mirror), so accuracy varies
  with signer, lighting, framing and camera angle.
- ASL only.

## Future work

- Get the missing WLASL100 videos (the authors share them on request) and retrain.
- Add face landmarks for non-manual signals.
- Continuous recognition with a CTC model instead of isolated words.
- Practice mode: add per-word tips and a timer.

## Credits

- Dataset: D. Li, C. Rodriguez, X. Yu, H. Li. *Word-level Deep Sign Language Recognition from
  Video: A New Large-scale Dataset and Methods Comparison.* WACV 2020.
  [github.com/dxli94/WLASL](https://github.com/dxli94/WLASL)
- Landmarks: [Google MediaPipe](https://ai.google.dev/edge/mediapipe) (Pose and Hand Landmarker).
- Inference: [ONNX Runtime Web](https://onnxruntime.ai/).
