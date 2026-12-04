"""Read WLASL_v0.3.json: the first N glosses (WLASL100 for N=100) and their instances."""
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Instance:
    video_id: str
    label: int
    split: str  # train | val | test
    frame_start: int  # 1-based
    frame_end: int  # inclusive, -1 = to the end
    fps: int


def load(json_path: Path, n_classes: int) -> tuple[list[str], list[Instance]]:
    """Return (glosses, instances) for the first n_classes glosses; label = gloss index."""
    entries = json.loads(Path(json_path).read_text())[:n_classes]
    glosses = [e["gloss"] for e in entries]
    instances = [
        Instance(i["video_id"], label, i["split"], i["frame_start"], i["frame_end"], i["fps"])
        for label, e in enumerate(entries)
        for i in e["instances"]
    ]
    return glosses, instances


def video_path(video_dir: Path, video_id: str) -> Path:
    return Path(video_dir) / f"{video_id}.mp4"
