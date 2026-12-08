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
| 2026-12-06 | 7a40272-dirty | control-speedaug | classes=100 hidden=192 epochs=150 seed=42 aug=on mirror=on velocity=on none=off | 71.5 | 93.3 | 69.0 | 89.0 |
| 2026-12-06 | 7a40272-dirty | none-0.3 | classes=100 hidden=192 epochs=150 seed=42 aug=on mirror=on velocity=on none=0.3 | 67.9 | 92.1 | 65.0 | 87.0 |
| 2026-12-06 | 5b8ffec | none-0.3-v2 | classes=100 hidden=192 epochs=150 seed=42 aug=on mirror=on velocity=on none=0.3 | 72.1 | 92.7 | 70.0 | 88.0 |
| 2026-12-06 | 5b8ffec | none-0.15-v2 | classes=100 hidden=192 epochs=150 seed=42 aug=on mirror=on velocity=on none=0.15 | 69.1 | 93.3 | 68.0 | 88.0 |
| 2026-12-08 | 8113d2f | talk0.5 | classes=100 hidden=192 epochs=150 seed=42 aug=on mirror=on velocity=on none=0.3 talk=0.5 | 69.7 | 91.5 | 67.0 | 86.0 |
| 2026-12-08 | 8113d2f | talk0.5 | classes=100 hidden=192 epochs=150 seed=43 aug=on mirror=on velocity=on none=0.3 talk=0.5 | 69.7 | 92.7 | 66.0 | 86.0 |
| 2026-12-08 | 8113d2f | control | classes=100 hidden=192 epochs=150 seed=43 aug=on mirror=on velocity=on none=0.3 talk=0.0 | 71.5 | 93.3 | 68.0 | 88.0 |
| 2026-12-08 | 24938de | talk0.25 | classes=100 hidden=192 epochs=150 seed=42 aug=on mirror=on velocity=on none=0.3 talk=0.25 | 72.1 | 92.1 | 69.0 | 85.0 |
| 2026-12-08 | 24938de | talk0.25 | classes=100 hidden=192 epochs=150 seed=43 aug=on mirror=on velocity=on none=0.3 talk=0.25 | 68.5 | 91.5 | 66.0 | 90.0 |
| 2026-12-08 | 24938de | talk0.15 | classes=100 hidden=192 epochs=150 seed=42 aug=on mirror=on velocity=on none=0.3 talk=0.15 | 68.5 | 92.7 | 66.0 | 86.0 |
| 2026-12-08 | 24938de | talk0.15 | classes=100 hidden=192 epochs=150 seed=43 aug=on mirror=on velocity=on none=0.3 talk=0.15 | 68.5 | 90.9 | 71.0 | 86.0 |

Note: rows marked `9e57285-dirty` ran while unrelated files (web/, ml/export_onnx.py, .gitignore)
were being edited; `git diff 9e57285 -- ml/train.py ml/model.py ml/features.py ml/config.py`
is empty, so they used the code at 9e57285.
Rows marked `7a40272-dirty` ran while web/ files and ml/tests/test_config.py were being edited;
ml/ code was at 7a40272.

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

(Model before the "not a sign" output, first accepted word only. The newer every-word replay is in
"Not a sign output" below.)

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

## "Not a sign" output (2026-12-06)

The model gets a 101st output, "not a sign"; when it is at least as likely as every word, the
window votes for nothing (`bestGuess` in recognizer.ts, `best_guess` in simulate_live.py).
Training negatives are cut from each split's own clips (`ml/negatives.py`), with no new footage:
the first or last 10-30% of a clip (hands rising or lowering), the end of one clip joined to the
start of another (the gap between two signs), and one frame held still with landmark-level jitter.

**Decided before training (val only; YouTube run once at the end):** ship if, at some threshold,
the share of val clips whose word is accepted stays >= 45.5% (old model at 0.6: 48.5%, minus 3 pp)
and wrong words per clip fall to <= 0.12 (old: 0.16, -25%), and whole-clip top-1 at 12.5 fps stays
within 3 pp of the old model (70.9%).

Every accepted word is counted (`python ml/simulate_live.py --model M`): "right" = clips whose word
was accepted at least once, "wrong/clip" = other accepted words per clip, precision = right words
/ all accepted words. Each val clip is followed by 0.5 s without hands.

| val, threshold 0.6 | right | wrong/clip | nothing | precision | whole-clip top-1, 25 / 12.5 / 8 fps |
|---|---|---|---|---|---|
| old model | 48.5% | 0.16 | 41.2% | 79.4% | 72.7 / 70.9 / 69.1 |
| control: new augmentation, no "not a sign" | 47.3% | 0.13 | 43.0% | 82.8% | 71.5 / 70.9 / – |
| first try (negatives shorter than signs) | 48.5% | 0.08 | 43.6% | 87.3% | 67.9 / 65.5 / 59.4 |
| **shipped** (negatives 30% of train clips) | **49.1%** | **0.10** | 43.0% | **85.8%** | 72.1 / 69.1 / 69.1 |
| negatives 15% | 46.1% | 0.09 | 46.1% | 85.3% | 69.1 / 69.7 / 69.1 |

The first try failed the 12.5 fps check: it called 7% of word clips at 12.5 fps (18% at 8 fps)
"not a sign", because its negatives had fewer distinct frames than the signs. Fixed by stretching
each negative to the length of a random clip by interpolation and by training signs down to 9 fps
(`AUG_SPEED`). The shipped model calls 4.2% of val word clips (6.1% at 12.5 fps) and 98% of generated
val negatives (secondary check: same generator) "not a sign"; test top-1 is 70.0%, as before.
Single seed (42) for each row; 1 val clip = 0.6 pp.

Shipped model at other thresholds (val, 25 fps): 0.4: 63.0% right / 0.22 wrong; 0.5: 55.8% / 0.12;
0.7: 42.4% / 0.07. The default threshold stays 0.6.

YouTube clips (the same 50 IDs as above, 42 still online; re-downloaded for this check and deleted
afterwards). Landmarks from the Python pipeline, each video decided at its end, so the old model's
numbers differ slightly from the browser run above:

| YouTube, 42 clips | threshold | right | wrong/clip | any wrong | nothing | precision |
|---|---|---|---|---|---|---|
| old model | 0.6 | 57.1% | 0.95 | 50.0% | 14.3% | 50.6% |
| shipped | 0.5 | 54.8% | 0.83 | 40.5% | 19.0% | 56.8% |
| **shipped** | **0.6** | **54.8%** | **0.48** | 35.7% | 23.8% | **68.3%** |
| shipped | 0.7 | 50.0% | 0.24 | 23.8% | 33.3% | 77.3% |

Wrong words per clip halve for one fewer right clip (24 -> 23 of 42).

The same 42 clips through the browser app's own modules (`web/e2e.html?live=<dir>`, 25 fps, default
settings; old model from the earlier browser run):

| YouTube, 42 clips, browser | right | wrong/clip | any wrong | nothing | precision |
|---|---|---|---|---|---|
| old model | 23 (54.8%) | 0.74 | 19 | 8 | 53.7% |
| **shipped** | **21 (50.0%)** | **0.45** | **15** | 11 | **65.5%** |
 The negatives contain no
talking or gesturing footage, which is where most of the remaining wrong words come from.


## Talking/gesturing negatives (2026-12-08) — talk share 0.25, seed 42 shipped

53 talk-to-camera YouTube sections (90 s each, one video per channel, none from the 42 test clips'
channels, no sign-language titles; `ml/talking_videos.tsv`), split by video 32/11/10. Only landmarks
are kept (`ml/talking.py`). Negatives keep a total ratio of 0.3; `--talk-share` of them are random
windows of this footage, trimmed, normalized and stretched to a sign clip's length.
New check: `simulate_live.py --talking val` = live-rule words accepted per minute of talking (all wrong).

Val, threshold 0.6. Controls: seed 42 = shipped model, seed 43 = control (talk share 0).

| model | right | wrong/clip | top-1 at 12.5 fps | talking words/min |
|---|---|---|---|---|
| shipped (s42) | 49.1% | 0.10 | 69.1% | 1.33 |
| control s43 | 53.3% | 0.14 | 70.3% | 1.94 |
| talk 0.5 s42 / s43 | 42.4% / 50.3% | 0.09 / 0.08 | 66.7% / 64.8% | 0.30 / 0.18 |
| talk 0.25 s42 / s43 | 49.7% / 46.7% | 0.09 / 0.12 | 66.1% / 67.3% | 0.36 / 0.61 |
| talk 0.15 s42 / s43 | 48.5% / 49.1% | 0.09 / 0.07 | 66.7% / 66.7% | 0.91 / 0.48 |
| shipped at threshold 0.7 | 42.4% | 0.07 | — | 0.67 |

- Round 1 (share 0.5) failed its rule (fixed absolute bars) on right% (s42) and 12.5 fps top-1 (s43).
  Talking windows then ran shorter than sign clips (median 34 vs 39 frames): fixed by stretching.
- Round 2 rule, written before training, paired with the same-seed control: talking words/min at
  most half, right within 3 pp, wrong/clip within +0.01, 12.5 fps top-1 within 3 pp, for both seeds.
  0.25 s42 passes; 0.25 s43 fails on right (46.7 vs 50.3); 0.15 s42 fails on talking (0.91 > 0.67);
  0.15 s43 fails on right (49.1 vs 50.3). No share passes for both seeds.
- Trade-off: talking footage cuts wrong words while talking by 55-85%, and costs roughly 0-6 pp of
  right words (seed-dependent). Every talking model beats simply raising the shipped model's
  threshold to 0.7 (42.4% right, 0.67 words/min).
- The user chose to ship talk 0.25 s42 (the only passing run) after two blocking checks, run once on
  it and the shipped model: test talking pool (10 videos), and the 42 YouTube clips (Python pipeline,
  second use; right clips must stay >= 21).

| model (threshold 0.6) | test talking words/min | YouTube right | YouTube wrong/clip | precision |
|---|---|---|---|---|
| previous (v2) | 1.20 | 23/42 (54.8%) | 0.48 | 68.8% |
| **talk 0.25 s42 (shipped)** | **0.40** | **23/42 (54.8%)** | **0.45** | 68.3% |

  fp16 export gives the same val numbers (49.7% right, 0.09 wrong/clip, 0.36 talking words/min).
  Previous checkpoint: `ml/checkpoints/main_before_talk.pt`. Caveat: the word cost is seed-dependent
  (s43 lost 3.6 pp right vs its control); 53 videos is a small, mostly seated-vlogger pool.
