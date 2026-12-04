"""Videos -> data/{split}/{video_id}_{label}.npy, raw (F, 49, 3) float32 landmarks.

MediaPipe Tasks PoseLandmarker (lite) + HandLandmarker (2 hands) in VIDEO mode,
parallel across cores, resumable, atomic writes. Usage: python ml/extract.py [--limit N] [--workers N]"""
