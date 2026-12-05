# Experiment log

Rows are appended by `train.py`. Every number has a command that regenerates it.

| date | git | run | hyperparameters | val top-1 | val top-5 | test top-1 | test top-5 |
|---|---|---|---|---|---|---|---|
| 2026-12-05 | 7182d8b | overfit-10cls | classes=10 hidden=192 epochs=60 seed=42 aug=off mirror=off velocity=on | 76.2 | 95.2 | 76.9 | 100.0 |
| 2026-12-05 | 7182d8b | main | classes=100 hidden=192 epochs=150 seed=42 aug=on mirror=on velocity=on | 72.7 | 88.5 | 70.0 | 86.0 |
| 2026-12-05 | 9e57285-dirty | main | classes=100 hidden=192 epochs=150 seed=43 aug=on mirror=on velocity=on | 71.5 | 92.7 | 71.0 | 90.0 |
| 2026-12-05 | 9e57285-dirty | no-velocity | classes=100 hidden=192 epochs=150 seed=42 aug=on mirror=on velocity=off | 70.3 | 88.5 | 71.0 | 87.0 |
| 2026-12-05 | 9e57285-dirty | no-mirror | classes=100 hidden=192 epochs=150 seed=42 aug=on mirror=off velocity=on | 69.1 | 87.3 | 70.0 | 91.0 |
| 2026-12-05 | 9e57285-dirty | hidden-128 | classes=100 hidden=128 epochs=150 seed=42 aug=on mirror=on velocity=on | 68.5 | 93.3 | 65.0 | 87.0 |
| 2026-12-05 | 9e57285-dirty | hidden-256 | classes=100 hidden=256 epochs=150 seed=42 aug=on mirror=on velocity=on | 69.7 | 93.3 | 67.0 | 87.0 |
| 2026-12-05 | 9e57285-dirty | no-velocity | classes=100 hidden=192 epochs=150 seed=43 aug=on mirror=on velocity=off | 70.9 | 91.5 | 72.0 | 87.0 |
| 2026-12-05 | 9e57285-dirty | no-mirror | classes=100 hidden=192 epochs=150 seed=43 aug=on mirror=off velocity=on | 71.5 | 89.1 | 70.0 | 87.0 |
| 2026-12-05 | 9e57285-dirty | hidden-128 | classes=100 hidden=128 epochs=150 seed=43 aug=on mirror=on velocity=on | 72.1 | 90.3 | 67.0 | 85.0 |
| 2026-12-05 | 9e57285-dirty | hidden-256 | classes=100 hidden=256 epochs=150 seed=43 aug=on mirror=on velocity=on | 72.1 | 90.9 | 70.0 | 90.0 |

Note: rows marked `9e57285-dirty` ran while unrelated files (web/, ml/export_onnx.py, .gitignore)
were being edited; `git diff 9e57285 -- ml/train.py ml/model.py ml/features.py ml/config.py`
is empty, so they used the code at 9e57285.

## Phase 4: ablations (mean of seeds 42 and 43)

Regenerate: `bash ml/run_ablations.sh` (plus `python ml/train.py --tag main` for seed 42).
Data: 747 train / 165 val / 100 test clips (Kaggle mirror, 1,013 of 2,038 WLASL100 videos).
Model choice is made on val only; test is reported once per run.

| setting | params | val top-1 | val top-5 | test top-1 | test top-5 |
|---|---|---|---|---|---|
| **main** (hidden 192, velocity, mirror aug) | 1.43 M | **72.1** | 90.6 | 70.5 | 88.0 |
| no velocity features | 1.40 M | 70.6 | 90.0 | 71.5 | 87.0 |
| no mirror augmentation | 1.43 M | 70.3 | 88.2 | 70.0 | 89.0 |
| hidden 128 | 0.67 M | 70.3 | 91.8 | 66.0 | 86.0 |
| hidden 256 | 2.48 M | 70.9 | 92.1 | 68.5 | 88.5 |

All differences are 1–2 pp on val, about the noise level (one val clip = 0.6 pp; the two main seeds
differ by 1.2 pp). Main keeps the best val top-1, so the shipped model is main seed 42 (`ml/model.pt`).

Most-confused pairs (main, `python ml/evaluate.py --split val`): cow -> computer (2); every other
pair occurs once (finish -> computer, what -> now, deaf -> cousin, full -> can, computer -> work,
yes -> short, fish -> how, before -> paper, africa -> orange). On test every confusion occurs once.
Confusion matrices: `ml/reports/confusion_{test,val}.png`.

## Live decision rule replayed on val clips

Regenerate: `python ml/simulate_live.py` (shipped `slr.onnx`, each video's real fps, 0.5 s without
hands after the sign, predict every 4 frames, 1.6 s window, first accepted word per clip).
165 val clips; each clip counts only its first accepted word (the live app keeps going after it);
"precision" = correct / (correct + wrong).

| threshold | votes | correct | wrong | nothing | precision |
|---|---|---|---|---|---|
| 0.4 | 3 | 57.6% | 22.4% | 20.0% | 72.0% |
| 0.5 | 3 | 52.1% | 17.0% | 30.9% | 75.4% |
| **0.6** (default) | 3 | **47.3%** | **11.5%** | **41.2%** | **80.4%** |
| 0.7 | 3 | 44.2% | 7.3% | 48.5% | 85.9% |
| 0.8 | 3 | 33.9% | 1.8% | 64.2% | 94.9% |
| 0.6 | 2 | 48.5% | 13.9% | 37.6% | 77.7% |

With the default settings about half the clips give the right first word, and 4 in 5 first
accepted words are right. Offline clip accuracy is 72.7%; the gap likely comes from the 1.6 s window seeing only part of a
longer clip and from the 3-vote requirement on short clips (5th–95th percentile of val clip length 1.0–3.4 s at 30 fps,
median 2.3 s; not measured against the window). The default
(0.6, 3 votes) is unchanged; the threshold slider in Settings trades misses for wrong words.

## YouTube clips through the browser app (2026-12-06)

Setup: 50 short public YouTube ASL clips for 27 hand-picked words of the 100, found by search
("<word> in ASL sign language", title must contain the word, at most 60 s, 2 per word where found;
YouTube IDs in WLASL's URL list skipped). The label is the searched word, matched on the title; the
footage was not checked by hand. Downloaded for this test only and deleted afterwards.

Method: each clip was replayed through the app's own modules (`web/e2e.html?live=<dir>`:
landmarks → recognizer → features → model at 25 frames per second, final decision when the clip
ends) in the Claude desktop app's built-in browser (Chromium); Chrome discarded the long-running
background tab. 9 clips were also played in real time in Chrome through the "Open a video file"
button: same hit/miss on all 9 (the word lists differ on 3), at 23–30 FPS on an M4.

| clips | right word added | distinct words added that were right |
|---|---|---|
| all 50 | 29 (58%) | 29 of 58 (50%) |
| 42 without Start ASL (a WLASL source, so possibly seen in training) | 23 (55%) | 23 of 48 (48%) |
| 38 with a single-sign title | 26 (68%) | 26 of 44 (59%) |
| 12 with a phrase, sentence or several signs in the title | 3 (25%) | 3 of 14 (21%) |

The single/multi split was made after seeing the results, from the titles alone. Failure modes:
words added while the person talks or gestures between signs (e.g. "white" four times during
"happy birthday"); "dog" is a frequent wrong guess (5 clips); 9 clips gave no word at all.
| 2026-12-06 | 7a40272-dirty | control-speedaug | classes=100 hidden=192 epochs=150 seed=42 aug=on mirror=on velocity=on none=off | 71.5 | 93.3 | 69.0 | 89.0 |
| 2026-12-06 | 7a40272-dirty | none-0.3 | classes=100 hidden=192 epochs=150 seed=42 aug=on mirror=on velocity=on none=0.3 | 67.9 | 92.1 | 65.0 | 87.0 |
