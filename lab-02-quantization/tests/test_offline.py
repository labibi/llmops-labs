import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench_utils import (
    agreement,
    is_correct,
    normalize,
    percentile,
    wilson_interval,
)


def test_normalize_and_correct():
    assert normalize("Rome.") == "rome"
    assert is_correct("La capitale est Rome.", ["rome"])
    assert is_correct("Mercure", ["mercure"])
    assert not is_correct("Romeo", ["rome"])


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([0, 10], 95) == 9.5


def test_wilson_wide_for_small_n():
    lo, hi = wilson_interval(14, 20)
    assert lo < 0.5          # 70 % sur 20 questions : intervalle très large
    assert hi > 0.85
    lo2, hi2 = wilson_interval(700, 1000)
    assert hi2 - lo2 < 0.06


def test_agreement():
    assert agreement(["Rome", "x"], ["rome.", "y"]) == 0.5
