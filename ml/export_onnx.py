"""model.pt -> slr.onnx (fp32, or int8 if test top-1 drops < 1 pp), labels.json and parity fixtures.

Writes web/public/models/{slr.onnx,labels.json} and web/tests/fixtures/parity.json.
Usage: python ml/export_onnx.py [--ckpt PATH]
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

import config
import features as F
import train
from evaluate import load_model

BUILD = config.ML_DIR / "build"


def export(model: torch.nn.Module, in_dim: int, path: Path) -> None:
    dummy = torch.zeros(1, config.T, in_dim)
    torch.onnx.export(model, (dummy,), str(path), input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=config.ONNX_OPSET, dynamo=False)


def session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def run(sess: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    return sess.run(["logits"], {"x": x})[0]


def top1(logits: np.ndarray, y: np.ndarray) -> float:
    return float((logits.argmax(1) == y).mean() * 100)


def fixtures(sess: ort.InferenceSession, n: int) -> list[dict]:
    """n real test clips (evenly spaced) + 2 synthetic edge cases (no pose, one hand)."""
    paths = sorted((config.DATA_DIR / "test").glob("*.npy"))
    raws = [np.load(paths[i]) for i in np.linspace(0, len(paths) - 1, n).round().astype(int)]
    no_pose = raws[0].copy()
    no_pose[:, : config.N_POSE] = 0
    one_hand = raws[1].copy()
    one_hand[:, config.LEFT_HAND] = 0
    out = []
    for raw in raws + [no_pose, one_hand]:
        x = F.prep(raw)
        if x is None:
            continue
        out.append({"raw": raw.reshape(len(raw), -1).tolist(), "frames": len(raw),
                    "feats": x.tolist(), "logits": run(sess, x[None])[0].tolist()})
    return out


def write_json_f32(obj, path: Path) -> None:
    """JSON with floats written at float32 precision (9 significant digits, exact round trip)."""
    def fmt(o):
        if isinstance(o, float):
            return float(f"{o:.9g}")
        if isinstance(o, list):
            return [fmt(v) for v in o]
        if isinstance(o, dict):
            return {k: fmt(v) for k, v in o.items()}
        return o
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fmt(obj), separators=(",", ":")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", type=Path, default=config.CHECKPOINT_PATH)
    a = ap.parse_args()

    model, c, labels = load_model(a.ckpt)
    assert c["velocity"] and c["in_dim"] == config.FEAT_DIM, "export needs the velocity model"
    BUILD.mkdir(exist_ok=True)
    fp32, int8 = BUILD / "slr_fp32.onnx", BUILD / "slr_int8.onnx"
    export(model, c["in_dim"], fp32)

    clips, y, _ = train.load_split("test", c["n_classes"])
    x = np.stack([train.to_input(s, True) for s in clips])
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    s32 = session(fp32)
    l32 = run(s32, x)
    diff = float(np.abs(l32[:50] - ref[:50]).max())
    print(f"fp32 ONNX vs PyTorch: max |diff| over {min(50, len(x))} test clips = {diff:.2e}")
    assert diff < 1e-4, "ONNX export does not match PyTorch"

    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    s8 = session(int8)
    l8 = run(s8, x)
    a32, a8 = top1(l32, y), top1(l8, y)
    size = lambda p: p.stat().st_size / 1e6  # noqa: E731
    print(f"fp32: {size(fp32):.2f} MB, test top-1 {a32:.1f}%")
    print(f"int8: {size(int8):.2f} MB, test top-1 {a8:.1f}% (drop {a32 - a8:+.1f} pp)")
    use_int8 = a32 - a8 < config.INT8_MAX_TOP1_DROP
    chosen, sess = (int8, s8) if use_int8 else (fp32, s32)
    print(f"shipping {'int8' if use_int8 else 'fp32'} ({chosen.name})")

    config.WEB_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(chosen, config.WEB_MODELS_DIR / "slr.onnx")
    (config.WEB_MODELS_DIR / "labels.json").write_text(json.dumps(labels))
    fx = fixtures(sess, config.N_PARITY_FIXTURES)
    write_json_f32({"quantized": use_int8, "fixtures": fx}, config.WEB_FIXTURES_PATH)
    print(f"wrote {config.WEB_MODELS_DIR / 'slr.onnx'}, labels.json, {len(fx)} parity fixtures")


if __name__ == "__main__":
    main()
