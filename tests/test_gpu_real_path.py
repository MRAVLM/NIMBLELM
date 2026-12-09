import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nimblelm import hardware


class _Props:
    name = "NVIDIA RTX 4060"
    total_memory = 8 * 1024**3


def test_gpu_detection_mocked():
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda i: _Props,
            memory_reserved=lambda i: 0,
        )
    )
    with patch.dict(sys.modules, {"torch": fake_torch}):
        name, total, free = hardware._gpu()
        assert name == "NVIDIA RTX 4060"
        assert total == 8.0
        assert free == 8.0


def test_backends_include_cuda_mocked():
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    with patch.dict(sys.modules, {"torch": fake_torch}):
        bs = hardware._backends()
        assert "cuda" in bs
