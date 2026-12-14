"""Local speech-to-text. No cloud call and no key.

Try faster-whisper first, then a whisper.cpp binary. If none is installed,
raise TranscribeUnavailable so the route can answer 501 with a clear message.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

MAX_AUDIO_BYTES = 25 * 1024 * 1024
_SUFFIXES = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".opus"}


class TranscribeUnavailable(RuntimeError):
    """No local speech backend is installed."""


def _normalize_language(language: str | None) -> str | None:
    if not language or language == "auto":
        return None
    return language.split("-")[0][:8]


def _faster_whisper(data: bytes, suffix: str, language: str | None, model_size: str) -> dict:
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        path = Path(tmp.name)
    try:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        segments, info = model.transcribe(str(path), language=language, vad_filter=True)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return {
            "text": text,
            "language": getattr(info, "language", language or "auto"),
            "backend": "faster-whisper",
            "model": model_size,
        }
    finally:
        path.unlink(missing_ok=True)


def _whisper_cpp(data: bytes, suffix: str, language: str | None) -> dict:
    binary = os.environ.get("NIMBLELM_WHISPER_BIN") or next(
        (found for name in ("whisper-cli", "whisper", "main") if (found := shutil.which(name))),
        None,
    )
    model = os.environ.get("NIMBLELM_WHISPER_MODEL")
    if not binary or not model:
        raise TranscribeUnavailable(
            "whisper.cpp needs a binary and a model. "
            "Set NIMBLELM_WHISPER_BIN and NIMBLELM_WHISPER_MODEL."
        )
    with tempfile.TemporaryDirectory() as tmp:
        audio = Path(tmp) / f"in{suffix}"
        audio.write_bytes(data)
        out = Path(tmp) / "out"
        command = [binary, "-m", model, "-f", str(audio), "-otxt", "-of", str(out)]
        if language:
            command += ["-l", language]
        try:
            result = subprocess.run(command, capture_output=True, timeout=300, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise TranscribeUnavailable(f"whisper.cpp failed: {type(exc).__name__}") from exc
        if result.returncode != 0:
            raise TranscribeUnavailable("whisper.cpp returned an error; run it by hand to see why")
        text = (out.with_suffix(".txt")).read_text(encoding="utf-8", errors="replace").strip()
    return {
        "text": text,
        "language": language or "auto",
        "backend": "whisper.cpp",
        "model": Path(model).name,
    }


def transcribe_bytes(
    data: bytes, filename: str = "audio.wav", language: str = "auto", model_size: str = "base"
) -> dict:
    if not data:
        raise ValueError("audio file is empty")
    if len(data) > MAX_AUDIO_BYTES:
        raise ValueError("audio file is too large; limit is 25 MB")
    suffix = Path(filename).suffix.lower() or ".wav"
    if suffix not in _SUFFIXES:
        suffix = ".wav"
    lang = _normalize_language(language)
    errors: list[str] = []
    try:
        return _faster_whisper(data, suffix, lang, model_size)
    except ImportError:
        errors.append("faster-whisper is not installed")
    except Exception as exc:  # pragma: no cover - depends on install
        errors.append(f"faster-whisper failed: {type(exc).__name__}")
    try:
        return _whisper_cpp(data, suffix, lang)
    except TranscribeUnavailable as exc:
        errors.append(str(exc))
    raise TranscribeUnavailable(
        "Local speech-to-text is not ready. Install faster-whisper (pip install faster-whisper) "
        "or set a whisper.cpp binary and model, then restart the gateway. Details: "
        + "; ".join(errors)
    )
