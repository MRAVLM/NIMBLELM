import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from nimblelm.optim import cached_normalize, dot, norm, softmax


def test_softmax():
    out = softmax([1.0, 2.0, 3.0])
    assert abs(sum(out) - 1.0) < 1e-9
    assert out[2] > out[1] > out[0]


def test_dot():
    assert abs(dot([1.0, 2.0], [3.0, 4.0]) - 11.0) < 1e-9


def test_norm():
    assert abs(norm([3.0, 4.0]) - 5.0) < 1e-9


def test_cached_normalize():
    assert cached_normalize("كتاب") == "کتاب"
