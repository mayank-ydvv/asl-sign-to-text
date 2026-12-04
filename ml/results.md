# Experiment log

Rows are appended by `train.py`. Every number has a command that regenerates it.

| date | git | run | hyperparameters | val top-1 | val top-5 | test top-1 | test top-5 |
|---|---|---|---|---|---|---|---|
| 2026-12-05 | 7182d8b | overfit-10cls | classes=10 hidden=192 epochs=60 seed=42 aug=off mirror=off velocity=on | 76.2 | 95.2 | 76.9 | 100.0 |
| 2026-12-05 | 7182d8b | main | classes=100 hidden=192 epochs=150 seed=42 aug=on mirror=on velocity=on | 72.7 | 88.5 | 70.0 | 86.0 |
