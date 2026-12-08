"""All constants for the ML pipeline. The data-contract values are mirrored in web/src/config.ts
(checked by ml/tests/test_config.py)."""
import os
from pathlib import Path

# ---- Paths (anchored to this file, never the CWD) ----
ML_DIR = Path(__file__).resolve().parent
ROOT = ML_DIR.parent
WLASL_DIR = Path(os.environ.get("WLASL_DIR", ROOT / "data" / "wlasl"))  # downloaded dataset
VIDEO_DIR = WLASL_DIR / "videos"
JSON_PATH = WLASL_DIR / "WLASL_v0.3.json"
DATA_DIR = Path(os.environ.get("SLR_DATA_DIR", ROOT / "data"))  # data/{train,val,test}/*.npy
LABELS_PATH = DATA_DIR / "labels.json"
MISSING_PATH = DATA_DIR / "missing.txt"
CHECKPOINT_PATH = ML_DIR / "model.pt"
REPORTS_DIR = ML_DIR / "reports"
RESULTS_PATH = ML_DIR / "results.md"
WEB_MODELS_DIR = ROOT / "web" / "public" / "models"
WEB_FIXTURES_PATH = ROOT / "web" / "tests" / "fixtures" / "parity.json"

# MediaPipe Tasks models: one committed copy, shared by Python and the browser.
POSE_MODEL_PATH = WEB_MODELS_DIR / "pose_landmarker_lite.task"
HAND_MODEL_PATH = WEB_MODELS_DIR / "hand_landmarker.task"

# ---- Data contract (spec section 5) ----
N_CLASSES = 100
NONE_CLASS = N_CLASSES  # extra model output: "not one of the words" (no vote)
N_OUT = N_CLASSES + 1
T = 32
POSE_IDX = [0, 11, 12, 13, 14, 15, 16]  # nose, L/R shoulder, L/R elbow, L/R wrist
N_POSE = len(POSE_IDX)
N_HAND = 21
LEFT_HAND = slice(N_POSE, N_POSE + N_HAND)  # rows 7..27
RIGHT_HAND = slice(N_POSE + N_HAND, N_POSE + 2 * N_HAND)  # rows 28..48
N_POINTS = N_POSE + 2 * N_HAND  # 49
POS_DIM = N_POINTS * 3  # 147
FEAT_DIM = 2 * POS_DIM  # 294: positions + velocities
MIRROR = [0, 2, 1, 4, 3, 6, 5] + list(range(28, 49)) + list(range(7, 28))
CLIP_MAX = 6.0
MIN_FRAMES = 4  # clips shorter than this after trim are dropped

# Set from findings in later phases.
# Phase 1 finding: videos/{video_id}.mp4 are already trimmed per instance, so frame_start/frame_end
# are NOT applied. WLASL's start_kit/preprocess.py cuts YouTube sources to the instance range before
# saving, and copies other sources whole. All 1,013 WLASL100 videos in the Kaggle mirror have
# frame_start=1, frame_end=-1, so the range is a no-op for them anyway (ml/check_data.py).
USE_FRAME_RANGE = False
# Phase 2 finding (python ml/inspect_landmarks.py --handedness 10): on unmirrored WLASL frames the
# MediaPipe label "Left" lands on the pose's left wrist for 91% of hands ("Right" -> right: 97%).
# Only used when no pose is detected; otherwise hands are matched to the pose wrists.
HANDEDNESS_LEFT_LABEL = "Left"

# ---- Reproducibility ----
SEED = 42

# ---- Model (spec section 7.4) ----
HIDDEN = 192
KERNEL = 5
GRU_LAYERS = 2
DROPOUT_IN = 0.2
DROPOUT_GRU = 0.3
DROPOUT_HEAD = 0.4

# ---- Training (spec section 7.5) ----
BATCH_SIZE = 64
EPOCHS = 150
LR = 1e-3
MAX_LR = 2e-3
WEIGHT_DECAY = 1e-2
LABEL_SMOOTHING = 0.1
AUG_CROP = (0.6, 1.0)  # a 1.6 s live window covers >= ~60% of most signs
AUG_SPEED = (0.35, 1.25)  # resample length x this: 9-31 fps for 25 fps videos
# "Not a sign" negatives, cut from the same split's clips (ml/negatives.py)
NONE_RATIO = 0.3  # negatives per epoch, as a fraction of the training clips
NEG_PART = (0.1, 0.3)  # lead-in/lead-out/transition pieces: this fraction of a clip's hand span
TALK_SHARE = 0.5  # share of the negatives cut from talking/gesturing footage (talking.py)
NEG_JITTER = 0.006  # per-frame landmark noise for still hands (normalized units; measured 0.003-0.03)
AUG_MIRROR_P = 0.5
AUG_ROT_DEG = 15.0
AUG_SCALE = (0.85, 1.15)
AUG_SHIFT = 0.1

# ---- Export ----
ONNX_OPSET = 17
INT8_MAX_TOP1_DROP = 1.0  # percentage points
N_PARITY_FIXTURES = 20

# ---- Live recognizer defaults (mirrored in config.ts) ----
WINDOW_S = 1.6
THRESHOLD = 0.6
VOTES = 3
PREDICT_EVERY = 4
MIN_WINDOW_FRAMES = 16
REPEAT_GAP_FRAMES = 10
