import re

import config

TS = (config.ROOT / "web" / "src" / "config.ts").read_text()


def ts_value(name: str) -> str:
    m = re.search(rf"export const {name}\b[^=]*=\s*(.+?);", TS, re.S)
    assert m, f"{name} not found in config.ts"
    return m.group(1)


def ts_int_list(name: str) -> list[int]:
    return [int(v) for v in re.findall(r"-?\d+", ts_value(name))]


def test_sizes():
    assert len(config.POSE_IDX) == 7
    assert config.N_POINTS == 49
    assert config.FEAT_DIM == 2 * 49 * 3 == 294


def test_mirror_is_involution():
    m = config.MIRROR
    assert sorted(m) == list(range(49))
    assert [m[i] for i in m] == list(range(49))


def test_contract_matches_web_config():
    assert ts_int_list("POSE_IDX") == config.POSE_IDX
    assert ts_int_list("MIRROR") == config.MIRROR
    for name in ["T", "N_CLASSES", "NONE_CLASS", "N_OUT", "N_POINTS", "POS_DIM", "FEAT_DIM", "VOTES", "PREDICT_EVERY",
                 "MIN_WINDOW_FRAMES", "REPEAT_GAP_FRAMES"]:
        assert int(ts_value(name)) == getattr(config, name), name
    assert ts_value("HANDEDNESS_LEFT_LABEL").strip("'\"") == config.HANDEDNESS_LEFT_LABEL
    for name in ["CLIP_MAX", "WINDOW_S", "THRESHOLD"]:
        assert float(ts_value(name)) == getattr(config, name), name
