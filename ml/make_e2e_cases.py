"""Prepare the browser end-to-end check (web/e2e.html): copy test videos and Python's results.

Writes web/e2e-data/ (git-ignored, served only by the dev server): {video_id}.mp4 and cases.json
with each clip's label, fps, Python landmarks (F x 147) and Python's top-1 class and probability from slr.onnx.

Usage: python ml/make_e2e_cases.py [--n 10] [--split test]
"""
import argparse
import json
import shutil

import numpy as np
import onnxruntime as ort

import check_data
import config
import features as F
import wlasl

OUT_DIR = config.ROOT / "web" / "e2e-data"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()

    sess = ort.InferenceSession(str(config.WEB_MODELS_DIR / "slr.onnx"), providers=["CPUExecutionProvider"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = []
    for path in sorted((config.DATA_DIR / a.split).glob("*.npy"))[: a.n]:
        vid, label = path.stem.rsplit("_", 1)
        video = wlasl.video_path(config.VIDEO_DIR, vid)
        raw = np.load(path)
        x = F.prep(raw)
        pred, prob = -1, 0.0
        if x is not None:
            z = sess.run(["logits"], {"x": x[None]})[0][0]
            e = np.exp(z - z.max())
            pred, prob = int(z.argmax()), float(e.max() / e.sum())
        shutil.copyfile(video, OUT_DIR / f"{vid}.mp4")
        cases.append({
            "id": vid,
            "label": int(label),
            "fps": (check_data.probe(video) or (0, 25.0))[1],
            "py_pred": pred,
            "py_p": round(prob, 4),
            "py_raw": np.round(raw.reshape(len(raw), -1), 3).tolist(),
        })
    (OUT_DIR / "cases.json").write_text(json.dumps(cases))
    print(f"{len(cases)} cases -> {OUT_DIR}")


if __name__ == "__main__":
    main()
