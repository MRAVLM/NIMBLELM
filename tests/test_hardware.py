import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nimblelm.hardware import detect, estimate_fit
from nimblelm.model_registry import recommend


def test_detect_returns_profile():
    hw = detect()
    assert hw.cpu_cores >= 1
    assert hw.ram_total_gb >= 0
    assert "cpu" in hw.backends


def test_estimate_fit():
    hw = detect()
    est = estimate_fit(hw, 0.6, 4, 2048)
    assert "total_gb" in est
    assert est["total_gb"] > 0


def test_recommend():
    hw = detect()
    r = recommend(hw)
    assert "model" in r
    assert "variant" in r
