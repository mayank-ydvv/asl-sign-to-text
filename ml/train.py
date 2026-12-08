"""Train the classifier with augmentation, keep the best-val checkpoint, test once, log to results.md.

The model has one output per word plus "not a sign" (index K for K classes), trained on negatives
cut from the same split's clips and from talking/gesturing footage (negatives.py, talking.py);
--no-none trains the words only.

Usage: python ml/train.py [--epochs N] [--hidden H] [--seed S] [--no-aug] [--no-mirror]
                          [--no-velocity] [--no-none] [--none-ratio R] [--talk-share P]
                          [--classes K] [--tag NAME]
                          [--out PATH]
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
import negatives
import talking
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
    """Random temporal crop, speed (frame rate), mirror, rotation, scale and shift of a normalized clip."""
    n = len(s)
    keep = min(n, max(config.MIN_FRAMES, round(n * rng.uniform(*config.AUG_CROP))))
    start = rng.integers(0, n - keep + 1)
    s = s[start: start + keep]
    m = max(config.MIN_FRAMES, round(keep * rng.uniform(*config.AUG_SPEED)))
    s = s[F.resample_idx(keep, m)]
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


@torch.no_grad()
def none_rate(model: nn.Module, x: torch.Tensor, none_idx: int) -> float:
    """% of inputs whose top-1 is "not a sign"."""
    model.eval()
    pred = torch.cat([model(x[i: i + 256]).argmax(1) for i in range(0, len(x), 256)])
    return (pred == none_idx).float().mean().item() * 100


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
    lines = config.RESULTS_PATH.read_text().splitlines(keepends=True)
    last = max((i for i, line in enumerate(lines) if line.startswith("| 20")), default=len(lines) - 1)
    lines.insert(last + 1, row)  # after the last run row, not after the sections below the table
    config.RESULTS_PATH.write_text("".join(lines))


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
    ap.add_argument("--no-none", action="store_true", help='no "not a sign" output (control)')
    ap.add_argument("--none-ratio", type=float, default=config.NONE_RATIO,
                    help="negatives per epoch as a fraction of the training clips")
    ap.add_argument("--talk-share", type=float, default=config.TALK_SHARE,
                    help="share of the negatives cut from talking footage (0: clips only)")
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
    train_x_clean = tensor(train_clips)
    train_t = torch.from_numpy(train_y).to(device)
    use_none = not a.no_none
    none_idx = a.classes  # "not a sign" output index
    n_neg = round(a.none_ratio * len(train_clips)) if use_none else 0
    # fixed validation negatives from val clips only (secondary check: they share the generator)
    vrng = np.random.default_rng(a.seed + 1)
    val_neg_x = tensor([negatives.sample(val_clips, vrng) for _ in range(len(val_clips))])
    # talking footage, split by video; val windows are fixed and reported on their own
    talk = [(x, fps) for _, x, fps in talking.load("train")] if use_none and a.talk_share > 0 else []
    val_talk = [(x, fps) for _, x, fps in talking.load("val")]
    val_talk_x = tensor([negatives.talking(val_talk, len(val_clips[i % len(val_clips)]), vrng)
                         for i in range(len(val_clips))]) if val_talk and use_none else None
    if use_none and a.talk_share > 0 and not talk:
        raise SystemExit("no talking footage: run ml/talking.py fetch/extract, or --talk-share 0")
    talk_share = a.talk_share if talk else 0.0
    print(f"talking footage: train {len(talk)} videos, val {len(val_talk)} | share {talk_share}")

    in_dim = config.FEAT_DIM if velocity else config.POS_DIM
    n_out = a.classes + 1 if use_none else a.classes
    model = SLRModel(in_dim, n_out, a.hidden).to(device)
    steps = math.ceil((len(train_clips) + n_neg) / config.BATCH_SIZE)
    opt = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=config.MAX_LR, epochs=a.epochs,
                                                steps_per_epoch=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    with open(config.LABELS_PATH) as f:
        labels = json.load(f)[: a.classes]
    cfg = {"in_dim": in_dim, "n_classes": a.classes, "n_out": n_out, "none": use_none,
           "none_ratio": a.none_ratio if use_none else 0.0, "talk_share": talk_share, "hidden": a.hidden, "velocity": velocity,
           "aug": not a.no_aug, "mirror": mirror_p > 0, "epochs": a.epochs, "seed": a.seed}
    best = (-1.0, -1.0)
    a.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        seqs = train_clips + [negatives.sample(train_clips, rng, talk, talk_share) for _ in range(n_neg)]
        ys = torch.cat([train_t, torch.full((n_neg,), none_idx, device=device)])
        perm = rng.permutation(len(seqs))
        tot_loss, correct = 0.0, 0
        for b in range(steps):
            idx = perm[b * config.BATCH_SIZE: (b + 1) * config.BATCH_SIZE]
            xb = torch.from_numpy(np.stack(
                [to_input(seqs[i] if a.no_aug else augment(seqs[i], rng, mirror_p), velocity)
                 for i in idx])).to(device)
            yb = ys[idx]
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
        vneg = none_rate(model, val_neg_x, none_idx) if use_none else float("nan")
        vtalk = none_rate(model, val_talk_x, none_idx) if val_talk_x is not None else float("nan")
        if (v1, v5) > best:
            best = (v1, v5)
            torch.save({"w": model.state_dict(), "labels": labels, "config": cfg}, a.out)
        print(f"ep {epoch:3d} | loss {tot_loss / len(seqs):.3f} | train acc "
              f"{100 * correct / len(seqs):5.1f} | val loss {vloss:.3f} top1 {v1:5.1f} "
              f"top5 {v5:5.1f} none {vneg:5.1f} talk {vtalk:5.1f} | lr {sched.get_last_lr()[0]:.2e} | "
              f"{time.time() - t0:.1f}s", flush=True)

    ck = torch.load(a.out, map_location=device)
    model.load_state_dict(ck["w"])
    tr1, tr5, _ = evaluate(model, train_x_clean, train_t)
    val = evaluate(model, val_x, val_t)[:2]
    test_clips, test_y, _ = load_split("test", a.classes)
    test = evaluate(model, tensor(test_clips), torch.from_numpy(test_y).to(device))[:2]
    print(f"best checkpoint: train {tr1:.1f}/{tr5:.1f} | val {val[0]:.1f}/{val[1]:.1f} | "
          f"test {test[0]:.1f}/{test[1]:.1f} (top-1/top-5, n_test={len(test_clips)})")
    if use_none:
        print(f'val negatives called "not a sign": {none_rate(model, val_neg_x, none_idx):.1f}% | '
              f'val words called "not a sign": {none_rate(model, val_x, none_idx):.1f}%')
        if val_talk_x is not None:
            print(f'val talking windows called "not a sign": '
                  f'{none_rate(model, val_talk_x, none_idx):.1f}%')
    if not a.no_log:
        hp = (f"classes={a.classes} hidden={a.hidden} epochs={a.epochs} seed={a.seed} "
              f"aug={'off' if a.no_aug else 'on'} mirror={'on' if mirror_p and not a.no_aug else 'off'} "
              f"velocity={'on' if velocity else 'off'} "
              f"none={a.none_ratio if use_none else 'off'} talk={talk_share}")
        append_result(a.tag, hp, val, test)


if __name__ == "__main__":
    main()
