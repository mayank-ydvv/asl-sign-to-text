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
