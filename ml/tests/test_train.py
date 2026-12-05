import numpy as np
import torch

import config
import evaluate
import features as F
import train
from model import SLRModel


def test_model_shapes_and_size():
    m = SLRModel(verbose=False).eval()
    out = m(torch.zeros(3, config.T, config.FEAT_DIM))
    assert out.shape == (3, config.N_CLASSES)
    n = sum(p.numel() for p in m.parameters())
    assert 1.3e6 < n < 1.5e6


def test_augment_keeps_missing_points_zero_and_bounds():
    rng = np.random.default_rng(0)
    s = rng.uniform(100, 500, (40, 49, 3)).astype(np.float32)
    s[:, 28:] = 0  # right hand never present
    s = F.normalize(s)
    for _ in range(20):
        a = train.augment(s, rng, mirror_p=0.0)
        lo = round(round(40 * config.AUG_CROP[0]) * config.AUG_SPEED[0])
        hi = round(40 * config.AUG_SPEED[1])
        assert lo <= len(a) <= hi and a.dtype == np.float32  # crop, then frame-rate change
        assert np.all(a[:, 28:] == 0)
        assert np.abs(a).max() <= config.CLIP_MAX
    mirrored = train.augment(s, rng, mirror_p=1.0)
    assert np.all(mirrored[:, 7:28] == 0)  # the hand moved to the other slot


def test_to_input_velocity_flag():
    s = F.normalize(np.random.default_rng(1).uniform(1, 2, (10, 49, 3)).astype(np.float32))
    assert train.to_input(s, True).shape == (32, 294)
    assert train.to_input(s, False).shape == (32, 147)


def test_topk_and_confusion():
    logits = torch.tensor([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1]])
    assert train.topk(logits, torch.tensor([1, 2]), ks=(1, 2)) == [50.0, 50.0]
    cm = evaluate.confusion(np.array([0, 1, 1]), np.array([0, 0, 1]), 2)
    assert cm.tolist() == [[1, 0], [1, 1]]
