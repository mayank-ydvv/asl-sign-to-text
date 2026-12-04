"""Train the classifier with augmentation, keep the best-val checkpoint, test once, log to results.md.

Usage: python ml/train.py [--epochs N] [--hidden H] [--seed S] [--no-aug] [--no-mirror]
                          [--no-velocity] [--classes K] [--tag NAME] [--out PATH]
"""
import argparse
import datetime as dt
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import config
import features as F
from model import SLRModel


# ---------------- data ----------------
def load_split(split: str, n_classes: int) -> tuple[list[np.ndarray], np.ndarray, list[str]]:
    """Normalized clips (trimmed, >= MIN_FRAMES frames), int64 labels, video ids."""
    clips, labels, ids = [], [], []
    for path in sorted((config.DATA_DIR / split).glob("*.npy")):
        vid, label = path.stem.rsplit("_", 1)
        if int(label) >= n_classes:
            continue
        s = F.trim(np.load(path))
        if len(s) < config.MIN_FRAMES:
            continue
        clips.append(F.normalize(s))
        labels.append(int(label))
        ids.append(vid)
    return clips, np.array(labels, dtype=np.int64), ids


def augment(s: np.ndarray, rng: np.random.Generator, mirror_p: float) -> np.ndarray:
    """Random temporal crop, mirror, rotation, scale and shift of a normalized clip."""
    n = len(s)
    keep = min(n, max(config.MIN_FRAMES, round(n * rng.uniform(*config.AUG_CROP))))
    start = rng.integers(0, n - keep + 1)
    s = s[start: start + keep]
    if rng.random() < mirror_p:
        s = F.mirror(s)
    mask = np.any(s != 0, axis=-1, keepdims=True)
    a = np.deg2rad(rng.uniform(-config.AUG_ROT_DEG, config.AUG_ROT_DEG))
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    k = rng.uniform(*config.AUG_SCALE)
    out = np.empty(s.shape, np.float64)
    out[..., :2] = (s[..., :2] @ rot.T) * k + rng.uniform(-config.AUG_SHIFT, config.AUG_SHIFT, 2)
    out[..., 2] = s[..., 2] * k
    out = np.clip(out, -config.CLIP_MAX, config.CLIP_MAX) * mask
    return out.astype(np.float32)


def to_input(s: np.ndarray, velocity: bool) -> np.ndarray:
    x = F.feats(F.resample(s))
    return x if velocity else x[:, : config.POS_DIM]


# ---------------- helpers ----------------
def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def topk(logits: torch.Tensor, y: torch.Tensor, ks=(1, 5)) -> list[float]:
    pred = logits.topk(max(ks), dim=1).indices
    hit = pred == y[:, None]
    return [hit[:, :k].any(dim=1).float().mean().item() * 100 for k in ks]


@torch.no_grad()
def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float, float]:
    """(top-1, top-5, mean loss) in eval mode."""
    model.eval()
    logits = torch.cat([model(x[i: i + 256]) for i in range(0, len(x), 256)])
    loss = nn.functional.cross_entropy(logits, y).item()
    return *topk(logits, y), loss


def git_hash() -> str:
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT,
                                    text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no",
                                         "--", ".", ":!ml/results.md"],
                                        cwd=config.ROOT, text=True).strip()
        return h + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def append_result(tag: str, hp: str, val: tuple, test: tuple) -> None:
    row = (f"| {dt.date.today()} | {git_hash()} | {tag} | {hp} | {val[0]:.1f} | {val[1]:.1f} | "
           f"{test[0]:.1f} | {test[1]:.1f} |\n")
    with open(config.RESULTS_PATH, "a") as f:
        f.write(row)


# ---------------- main ----------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--hidden", type=int, default=config.HIDDEN)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--classes", type=int, default=config.N_CLASSES, help="use labels < K only")
    ap.add_argument("--no-aug", action="store_true", help="no augmentation (overfit/bug check)")
    ap.add_argument("--no-mirror", action="store_true", help="augmentation without mirroring")
    ap.add_argument("--no-velocity", action="store_true", help="positions only (ablation)")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--out", type=Path, default=config.CHECKPOINT_PATH)
    ap.add_argument("--no-log", action="store_true", help="don't append to results.md")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    device = pick_device()
    velocity = not a.no_velocity
    mirror_p = 0.0 if a.no_mirror else config.AUG_MIRROR_P

    train_clips, train_y, _ = load_split("train", a.classes)
    val_clips, val_y, _ = load_split("val", a.classes)
    print(f"device {device} | train {len(train_clips)} | val {len(val_clips)} | classes {a.classes}")

    def tensor(clips):
        return torch.from_numpy(np.stack([to_input(s, velocity) for s in clips])).to(device)

    val_x, val_t = tensor(val_clips), torch.from_numpy(val_y).to(device)
    train_x_clean = tensor(train_clips)  # used directly when --no-aug
    train_t = torch.from_numpy(train_y).to(device)

    in_dim = config.FEAT_DIM if velocity else config.POS_DIM
    model = SLRModel(in_dim, a.classes, a.hidden).to(device)
    steps = math.ceil(len(train_clips) / config.BATCH_SIZE)
    opt = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=config.MAX_LR, epochs=a.epochs,
                                                steps_per_epoch=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    with open(config.LABELS_PATH) as f:
        labels = json.load(f)[: a.classes]
    cfg = {"in_dim": in_dim, "n_classes": a.classes, "hidden": a.hidden, "velocity": velocity,
           "aug": not a.no_aug, "mirror": mirror_p > 0, "epochs": a.epochs, "seed": a.seed}
    best = (-1.0, -1.0)
    a.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(len(train_clips))
        tot_loss, correct = 0.0, 0
        for b in range(steps):
            idx = perm[b * config.BATCH_SIZE: (b + 1) * config.BATCH_SIZE]
            if a.no_aug:
                xb = train_x_clean[idx]
            else:
                xb = torch.from_numpy(np.stack(
                    [to_input(augment(train_clips[i], rng, mirror_p), velocity) for i in idx])).to(device)
            yb = train_t[idx]
            with torch.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = loss_fn(logits, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_loss += loss.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()
        v1, v5, vloss = evaluate(model, val_x, val_t)
        if (v1, v5) > best:
            best = (v1, v5)
            torch.save({"w": model.state_dict(), "labels": labels, "config": cfg}, a.out)
        print(f"ep {epoch:3d} | loss {tot_loss / len(train_clips):.3f} | train acc "
              f"{100 * correct / len(train_clips):5.1f} | val loss {vloss:.3f} top1 {v1:5.1f} "
              f"top5 {v5:5.1f} | lr {sched.get_last_lr()[0]:.2e} | {time.time() - t0:.1f}s", flush=True)

    ck = torch.load(a.out, map_location=device)
    model.load_state_dict(ck["w"])
    tr1, tr5, _ = evaluate(model, train_x_clean, train_t)
    val = evaluate(model, val_x, val_t)[:2]
    test_clips, test_y, _ = load_split("test", a.classes)
    test = evaluate(model, tensor(test_clips), torch.from_numpy(test_y).to(device))[:2]
    print(f"best checkpoint: train {tr1:.1f}/{tr5:.1f} | val {val[0]:.1f}/{val[1]:.1f} | "
          f"test {test[0]:.1f}/{test[1]:.1f} (top-1/top-5, n_test={len(test_clips)})")
    if not a.no_log:
        hp = (f"classes={a.classes} hidden={a.hidden} epochs={a.epochs} seed={a.seed} "
              f"aug={'off' if a.no_aug else 'on'} mirror={'on' if mirror_p and not a.no_aug else 'off'} "
              f"velocity={'on' if velocity else 'off'}")
        append_result(a.tag, hp, val, test)


if __name__ == "__main__":
    main()
