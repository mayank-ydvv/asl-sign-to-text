import numpy as np
import torch

import config
import export_onnx
from model import SLRModel


def test_onnx_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    model = SLRModel(verbose=False).eval()
    path = tmp_path / "m.onnx"
    export_onnx.export(model, config.FEAT_DIM, path)
    x = np.random.default_rng(0).normal(size=(5, config.T, config.FEAT_DIM)).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    out = export_onnx.run(export_onnx.session(path), x)  # batch 5: dynamic batch axis works
    assert out.shape == (5, config.N_CLASSES)
    assert np.abs(out - ref).max() < 1e-4
