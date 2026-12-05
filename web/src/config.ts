// Constants mirrored from ml/config.py. Contract values are checked by ml/tests/test_config.py.

export const T = 32;
export const N_CLASSES = 100;
/** Extra model output after the words: "not a sign" (votes for nothing). */
export const NONE_CLASS = 100;
export const N_OUT = 101;
export const N_POINTS = 49;
export const POS_DIM = 147;
export const FEAT_DIM = 294;
export const CLIP_MAX = 6.0;
export const POSE_IDX: readonly number[] = [0, 11, 12, 13, 14, 15, 16];
// Swap L/R pose pairs and the two hands; x is negated separately.
export const MIRROR: readonly number[] = [
  0, 2, 1, 4, 3, 6, 5,
  28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
  7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
];

// MediaPipe handedness label of the signer's left hand on unmirrored frames (ml/config.py finding).
export const HANDEDNESS_LEFT_LABEL = 'Left';

// Live recognizer defaults (adjustable in Settings).
export const WINDOW_S = 1.6;
export const THRESHOLD = 0.6;
export const VOTES = 3;
export const PREDICT_EVERY = 4;
export const MIN_WINDOW_FRAMES = 16;
export const REPEAT_GAP_FRAMES = 10;
export const RING_CAPACITY = 96;

// Asset URLs relative to the deploy base, so GitHub Pages subpaths work.
const BASE = import.meta.env.BASE_URL;
export const MODEL_URLS = {
  pose: `${BASE}models/pose_landmarker_lite.task`,
  hand: `${BASE}models/hand_landmarker.task`,
  slr: `${BASE}models/slr.onnx`,
  labels: `${BASE}models/labels.json`,
} as const;
