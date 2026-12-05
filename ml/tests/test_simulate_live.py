import numpy as np

from simulate_live import first_accept


def p(cls: int, conf: float, n: int = 5) -> np.ndarray:
    out = np.full(n, (1 - conf) / (n - 1))
    out[cls] = conf
    return out


def test_needs_unanimous_votes_above_threshold():
    assert first_accept([p(1, 0.9), p(1, 0.9), p(1, 0.9)], 0.6, 3) == 1
    assert first_accept([p(1, 0.9), p(2, 0.9), p(1, 0.9)], 0.6, 3) == -1
    assert first_accept([p(1, 0.9), p(1, 0.5), p(1, 0.9)], 0.6, 3) == -1


def test_no_hands_breaks_the_run():
    assert first_accept([p(1, 0.9), None, p(1, 0.9), p(1, 0.9)], 0.6, 3) == -1
    assert first_accept([None, p(3, 0.9), p(3, 0.9), p(3, 0.9)], 0.6, 3) == 3
