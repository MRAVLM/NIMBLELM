"""Parity tests: the Rust core must match the pure-Python reference exactly.

Skipped when the extension is not built (plain checkout or CI without Rust).
"""

from __future__ import annotations

import json
import re

import pytest
from llm_gateway import optimize

pytestmark = pytest.mark.skipif(
    not optimize.has_rust(), reason="Rust core (nimblelm_core) is not built"
)

_FOREIGN_RE = re.compile(
    "[\u3400-\u9FFF\uF900-\uFAFF\u3040-\u30FF\uAC00-\uD7AF\u0400-\u04FF]"
)
_DBL_SPACE_RE = re.compile(r" {2,}")


def py_clean(text: str) -> str:
    cleaned = _FOREIGN_RE.sub("", text)
    if cleaned == text:
        return text
    return _DBL_SPACE_RE.sub(" ", cleaned)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "hello world",
        "hello   world",
        "سلام دنیا",
        "سلام 世界 دنیا",
        "Привет  мир",
        "mixed 中文 and 123   spaces",
        "한국어 テスト 中文",
        "a\u0400\u04FFb",
    ],
)
def test_clean_generated_text_matches_reference(text: str) -> None:
    assert optimize.clean_generated_text(text) == py_clean(text)


@pytest.mark.parametrize(
    "text",
    ["", "hello", "سلام", "שלום", "٤٥٦ ۱۲۳", "mixed سلام text", "中文", "Привет"],
)
def test_has_rtl_matches_reference(text: str) -> None:
    expected = bool(optimize._RTL_RE.search(text)) if optimize._RTL_RE else False
    # _RTL_RE lives in the module even when the Rust path is active.
    assert optimize.has_rtl(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "hello world",
        "سلام دنیا",
        "سلام hello 世界",
        "Привет мир hello",
        "สวัสดี hello",
        "日本語 한국어",
        "aabbbcccc",
        "αβγ سلام Привет",
    ],
)
def test_detect_scripts_matches_reference(text: str) -> None:
    found: list[tuple[int, str]] = []
    for name, pattern in optimize._SCRIPT_RE.items():
        if name in optimize._ALWAYS_BLOCKS:
            continue
        count = len(pattern.findall(text))
        if count:
            found.append((count, name))
    found.sort(reverse=True)
    expected = [name for _, name in found]
    assert optimize.detect_scripts(text) == expected


def _py_relay(
    raw: str, model: str, *, clean: bool, forward_usage: bool
) -> tuple[list[dict], bool, dict | None]:
    frames: list[dict] = []
    has_text = False
    usage: dict | None = None
    for line in raw.splitlines():
        if not line.strip() or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        data = json.loads(payload)
        data["model"] = model
        for choice in data.get("choices") or []:
            for key in ("delta", "message"):
                part = choice.get(key)
                if not isinstance(part, dict):
                    continue
                if "reasoning" in part:
                    reasoning = part.pop("reasoning")
                    if reasoning and not part.get("reasoning_content"):
                        part["reasoning_content"] = reasoning
                if clean and isinstance(part.get("content"), str):
                    part["content"] = py_clean(part["content"])
            delta = choice.get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                has_text = True
        usage = data.get("usage") or usage
        if not forward_usage and "usage" in data:
            del data["usage"]
            if not data.get("choices"):
                continue
        frames.append(data)
    return frames, has_text, usage


def test_relay_process_matches_reference_across_any_split() -> None:
    raw = (
        ': keep-alive\n\n'
        'data: {"choices":[{"index":0,"delta":{"content":"tok0 "},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{"reasoning":"why "},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{"content":"سلام 世界 "},"finish_reason":null}]}\r\n\r\n'
        'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":4}}\n\n'
        "data: [DONE]\n\n"
    )
    for clean in (False, True):
        for forward_usage in (False, True):
            expected_frames, expected_text, expected_usage = _py_relay(
                raw, "m", clean=clean, forward_usage=forward_usage
            )
            for split in range(len(raw) + 1):
                frames: list[dict] = []
                has_text = False
                usage: dict | None = None
                done = False
                buffer = ""
                for chunk, finished in ((raw[:split], False), (raw[split:], True)):
                    result = optimize.relay_process(
                        buffer + chunk,
                        "m",
                        clean_output=clean,
                        forward_usage=forward_usage,
                        finished=finished,
                    )
                    assert result is not None
                    buffer, batch, usage_json, done = result
                    if usage_json is not None:
                        usage = json.loads(usage_json)
                    for frame, frame_has_text in batch:
                        frames.append(json.loads(frame.removeprefix("data: ").strip()))
                        has_text = has_text or frame_has_text
                    if done:
                        break
                assert frames == expected_frames, (clean, forward_usage, split)
                assert has_text == expected_text
                assert usage == expected_usage
                assert done


def test_relay_process_strips_usage_only_chunk_and_flushes_without_newline() -> None:
    result = optimize.relay_process(
        'data: {"choices":[],"usage":{"completion_tokens":2}}',
        "m",
        clean_output=False,
        forward_usage=False,
        finished=True,
    )
    assert result == ("", [], '{"completion_tokens":2}', False)

    result = optimize.relay_process(
        'data: {"choices":[{"delta":{"content":"hi"}}]}',
        "m",
        clean_output=False,
        forward_usage=False,
        finished=True,
    )
    assert result is not None
    _, frames, _, _ = result
    assert len(frames) == 1
    assert json.loads(frames[0][0].removeprefix("data: "))["model"] == "m"


def test_relay_process_raises_value_error_on_upstream_error() -> None:
    with pytest.raises(ValueError, match="upstream inference failed"):
        optimize.relay_process(
            'data: {"error":{"message":"boom"}}\n',
            "m",
            clean_output=False,
            forward_usage=False,
            finished=True,
        )


@pytest.mark.parametrize(
    "text",
    ["", "hello", "كتاب   دنيا", "سلام   دنیا", "  leading and trailing  ", "متن\u200cنیم\u200cفاصله"],
)
def test_persian_normalize_matches_reference(text: str) -> None:
    from nimblelm.persian import normalize

    expected = text.translate(
        str.maketrans(
            {
                "ك": "ک",
                "ي": "ی",
                "٤": "۴",
                "٥": "۵",
                "٦": "۶",
                "٠": "۰",
                "١": "۱",
                "٢": "۲",
                "٣": "۳",
                "٧": "۷",
                "٨": "۸",
                "٩": "۹",
            }
        )
    )
    import unicodedata

    expected = re.sub(r"\s+", " ", unicodedata.normalize("NFC", expected)).strip()
    assert normalize(text) == expected
    assert normalize(text) == expected


def test_persian_char_stats_matches_reference() -> None:
    from nimblelm.persian import char_stats, has_persian

    samples = ["سلام hello", "hello", "", "۱۲۳ abc 456", "سلام دنیا"]
    for text in samples:
        persian = sum(1 for c in text if "\u0600" <= c <= "\u06ff")
        latin = sum(1 for c in text if c.isascii() and c.isalpha())
        assert char_stats(text) == {
            "chars": len(text),
            "words": len(text.split()),
            "persian_chars": persian,
            "latin_chars": latin,
            "has_rtl": persian > 0,
        }
        assert has_persian(text) == (persian > 0)
