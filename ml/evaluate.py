"""Test-set top-1/top-5, per-class accuracy CSV, confusion matrix PNG, most-confused pairs.

Outputs go to ml/reports/. Usage: python ml/evaluate.py [--ckpt PATH] [--split test|val]
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import config  # noqa: E402
import train  # noqa: E402
from model import SLRModel  # noqa: E402


def load_model(path: Path) -> tuple[SLRModel, dict, list[str]]:
    ck = torch.load(path, map_location="cpu")
    c = ck["config"]
    model = SLRModel(c["in_dim"], c.get("n_out", c["n_classes"]), c["hidden"], verbose=False)
    model.load_state_dict(ck["w"])
    return model.eval(), c, ck["labels"]


def confusion(y: np.ndarray, pred: np.ndarray, n: int, n_pred: int | None = None) -> np.ndarray:
    """(n, n_pred) counts; n_pred > n when the model has a "not a sign" column."""
    cm = np.zeros((n, n_pred or n), np.int64)
    np.add.at(cm, (y, pred), 1)
    return cm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", type=Path, default=config.CHECKPOINT_PATH)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    a = ap.parse_args()

    model, c, labels = load_model(a.ckpt)
    clips, y, _ = train.load_split(a.split, c["n_classes"])
    x = torch.from_numpy(np.stack([train.to_input(s, c["velocity"]) for s in clips]))
    with torch.no_grad():
        logits = model(x)
    top1, top5 = train.topk(logits, torch.from_numpy(y))
    pred = logits.argmax(1).numpy()
    n = c["n_classes"]
    cm = confusion(y, pred, n, c.get("n_out", n))
    cols = labels + ["(not a sign)"] * (cm.shape[1] - n)

    out = config.REPORTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    support = cm.sum(axis=1)
    with open(out / f"per_class_{a.split}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "gloss", "n", "correct", "accuracy"])
        for k in range(n):
            acc = cm[k, k] / support[k] if support[k] else float("nan")
            w.writerow([k, labels[k], support[k], cm[k, k], f"{acc:.3f}"])

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(cm, cmap="Blues")
    ax.set(xlabel="predicted", ylabel="true", title=f"Confusion matrix ({a.split}, top-1 {top1:.1f}%)")
    ax.set_xticks(range(cm.shape[1]), cols, rotation=90, fontsize=5)
    ax.set_yticks(range(n), labels, fontsize=5)
    fig.tight_layout()
    fig.savefig(out / f"confusion_{a.split}.png", dpi=150)

    off = cm.copy()
    off[np.arange(n), np.arange(n)] = 0
    order = np.argsort(off, axis=None)[::-1][:10]
    pairs = [(int(i), int(j), int(off[i, j])) for i, j in zip(*np.unravel_index(order, off.shape))
             if off[i, j] > 0]
    lines = [f"{labels[i]} -> {cols[j]}: {k}" for i, j, k in pairs]
    (out / f"confused_{a.split}.txt").write_text("\n".join(lines) + "\n")

    print(f"{a.split}: n={len(y)} top-1 {top1:.1f}% top-5 {top5:.1f}%")
    print("most confused (true -> predicted: count):")
    print("\n".join("  " + s for s in lines))
    print(f"reports in {out}")


if __name__ == "__main__":
    main()
