"""model.pt -> slr.onnx, labels.json and parity fixtures.

Three candidates are built and scored on test: fp32, int8 (dynamic, Linear layers only) and fp16
weight storage (weights stored as float16 with a Cast back to float32, so all math stays float32).
The smallest one whose test top-1 is within INT8_MAX_TOP1_DROP pp of fp32 is shipped.

Writes web/public/models/{slr.onnx,labels.json} and web/tests/fixtures/parity.json.
Usage: python ml/export_onnx.py [--ckpt PATH]
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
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


def fp16_storage(src: Path, dst: Path, min_size: int = 1024) -> None:
    """Store float32 initializers with >= min_size values as float16 + Cast(to float32)."""
    m = onnx.load(str(src))
    g = m.graph
    casts = []
    for init in list(g.initializer):
        if init.data_type != TensorProto.FLOAT or int(np.prod(init.dims)) < min_size:
            continue
        half = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name + "_fp16")
        g.initializer.remove(init)
        g.initializer.append(half)
        casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT))
    for node in reversed(casts):
        g.node.insert(0, node)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))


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
    fp32, int8, fp16 = (BUILD / f"slr_{n}.onnx" for n in ("fp32", "int8", "fp16w"))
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

    # ConvInteger has no CPU/wasm kernel in onnxruntime, and dynamic quantization cannot touch the
    # GRU (most of the weights), so only the MatMul/Gemm (Linear) weights are quantized.
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gemm"])
    fp16_storage(fp32, fp16)

    size = lambda p: p.stat().st_size / 1e6  # noqa: E731
    a32 = top1(l32, y)
    cands = []
    for name, path in (("fp32", fp32), ("int8", int8), ("fp16w", fp16)):
        sess = session(path)
        logits = run(sess, x)
        acc = top1(logits, y)
        print(f"{name:>5}: {size(path):.2f} MB, test top-1 {acc:.1f}% (vs fp32 {acc - a32:+.1f} pp), "
              f"max |logit diff| vs fp32 {np.abs(logits - l32).max():.1e}")
        if a32 - acc < config.INT8_MAX_TOP1_DROP:
            cands.append((size(path), name, path, sess))
    _, name, chosen, sess = min(cands)
    print(f"shipping {name} ({chosen.name}, {size(chosen):.2f} MB)")

    config.WEB_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(chosen, config.WEB_MODELS_DIR / "slr.onnx")
    (config.WEB_MODELS_DIR / "labels.json").write_text(json.dumps(labels))
    fx = fixtures(sess, config.N_PARITY_FIXTURES)
    write_json_f32({"model": name, "fixtures": fx}, config.WEB_FIXTURES_PATH)
    print(f"wrote {config.WEB_MODELS_DIR / 'slr.onnx'}, labels.json, {len(fx)} parity fixtures")


if __name__ == "__main__":
    main()
