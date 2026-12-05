import numpy as np

import config
from simulate_live import best_guess, run_live

FPS = 25.0


class FakeModel:
    """Predicts the class written in the last window frame's first hand point (0.9 confidence)."""

    def probs(self, key, win: np.ndarray) -> np.ndarray:
        cls = int(win[-1, config.N_POSE, 0]) - 1
        out = np.full(config.N_OUT, 0.1 / (config.N_OUT - 1))
        out[cls] = 0.9
        return out


def frames(cls: int | None, n: int) -> np.ndarray:
    raw = np.zeros((n, config.N_POINTS, 3), np.float32)
    raw[:, 1:3] = 1  # shoulders
    if cls is not None:
        raw[:, config.N_POSE] = cls + 1
    return raw


def live(raw, votes=3, final=False):
    return run_live(FakeModel(), raw, FPS, 0.6, votes, 4, "clip", final)


def test_accepts_once_while_the_hands_stay():
    assert live(frames(5, 80)) == [5]


def test_same_word_again_only_after_the_hands_left():
    gap = lambda n: np.concatenate([frames(5, 40), frames(None, n), frames(5, 40)])  # noqa: E731
    assert live(gap(12)) == [5, 5]
    assert live(gap(5)) == [5]


def test_not_a_sign_never_votes():
    assert live(frames(config.NONE_CLASS, 80)) == []


def test_final_decision_at_the_end_of_a_video():
    raw = frames(7, 20)
    assert live(raw, votes=5) == []
    assert live(raw, votes=5, final=True) == [7]


def test_best_guess_prefers_not_a_sign_on_ties():
    p = np.zeros(config.N_OUT)
    p[3] = p[config.NONE_CLASS] = 0.5
    assert best_guess(p) == (-1, 0.5)
    assert best_guess(p[: config.N_CLASSES]) == (3, 0.5)  # model without the extra output
