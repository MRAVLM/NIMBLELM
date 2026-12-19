"""Inference-side optimization: prompt budgets, response cache and prompt polish.

The gateway is not the token generator, so it cannot make a model faster by itself.
It can still remove work: send fewer history characters, reuse deterministic answers,
and turn a vague prompt into a structured one before the model sees it.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

try:
    # Rust core (rust/nimblelm-core): text scans and SSE chunks. Missing on a
    # plain checkout without the built extension; the Python paths below are
    # the reference and stay active as the fallback.
    import nimblelm_core as _core
except Exception:  # pragma: no cover
    _core = None

Json = dict[str, Any]

_RTL_RE = re.compile(r"[\u0590-\u05FF\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_SPACE_RE = re.compile(r"[ \t]+")
# Scripts a Persian/English chat answer must never contain. The small model
# sometimes emits these glyphs mid-sentence; strip them in the relay so the
# user never sees them, whatever the sampling did.
_FOREIGN_SCRIPT_RE = re.compile(
    "[\u3400-\u9FFF\uF900-\uFAFF\u3040-\u30FF\uAC00-\uD7AF\u0400-\u04FF]"
)
_DBL_SPACE_RE = re.compile(r" {2,}")


def has_rust() -> bool:
    return _core is not None


def relay_process(
    buffer: str, model_id: str, *, clean_output: bool, forward_usage: bool, finished: bool
) -> tuple[str, list[tuple[str, bool]], str | None, bool] | None:
    """Process one SSE text batch in Rust, or None when the core is not built.

    Returns ``(remaining, [(sse_frame, has_generated_text)], usage_json, done)``.
    """
    if _core is None:
        return None
    remaining, frames, usage, done = _core.relay_process(
        buffer, model_id, clean_output, forward_usage, finished
    )
    return (
        str(remaining),
        [(str(frame), bool(has_text)) for frame, has_text in frames],
        str(usage) if usage is not None else None,
        bool(done),
    )


def ollama_relay_process(
    buffer: str,
    model_id: str,
    *,
    chat_id: str,
    created: int,
    sent_role: bool,
    tool_count: int,
    clean_output: bool,
    forward_usage: bool,
    finished: bool,
) -> tuple[str, list[tuple[str, bool]], str | None, bool, bool, int] | None:
    """Process one native Ollama NDJSON batch in Rust, or None without the core.

    Returns ``(remaining, [(sse_frame, has_generated_text)], usage_json, done,
    sent_role, tool_count)``. Every engine's streaming relay (OpenAI-style SSE for
    llama.cpp, MLX and OpenAI backends, plus native Ollama lines) runs in Rust.
    """
    if _core is None:
        return None
    remaining, frames, usage, done, sent_role_out, tool_count_out = _core.ollama_relay_process(
        buffer,
        model_id,
        chat_id,
        created,
        sent_role,
        tool_count,
        clean_output,
        forward_usage,
        finished,
    )
    return (
        str(remaining),
        [(str(frame), bool(has_text)) for frame, has_text in frames],
        str(usage) if usage is not None else None,
        bool(done),
        bool(sent_role_out),
        int(tool_count_out),
    )


def clean_generated_text(text: str) -> str:
    """Remove foreign-script glyphs the small model leaks into answers."""
    if not text:
        return text
    if _core is not None:
        return str(_core.clean_generated_text(text))
    cleaned = _FOREIGN_SCRIPT_RE.sub("", text)
    if cleaned == text:
        return text
    return _DBL_SPACE_RE.sub(" ", cleaned)


def clean_payload_text(payload: Json) -> Json:
    """Strip foreign-script glyphs from every text part of a chat payload."""
    for choice in payload.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        for key in ("delta", "message", "text"):
            part = choice.get(key)
            if isinstance(part, dict) and isinstance(part.get("content"), str):
                part["content"] = clean_generated_text(part["content"])
            elif isinstance(part, str):
                choice[key] = clean_generated_text(part)
    return payload
# --- Language-lock grammar (GBNF) -------------------------------------------------
# A small local model sometimes mixes scripts mid-answer (Chinese/Cyrillic
# glyphs inside a Persian sentence, Latin words inside a Russian one, ...).
# Post-hoc stripping only hides the leak; it cannot fix the invented word.
# llama.cpp can instead forbid the other scripts at decode time with a GBNF
# grammar built from the *user's own* script: any Unicode block the user
# already wrote in stays allowed, everything else is masked out.
# This is server-native (no download, no cost) and helps every language,
# not just Persian. The gateway only sends it to llama.cpp backends and
# only for plain chat (never for tools, code, or image requests).

_SCRIPT_BLOCKS: tuple[tuple[str, str], ...] = (
    # (name, GBNF char-class fragment)
    ("latin", r"\u0020-\u007E\u00C0-\u024F\u2013\u2019"),
    ("arabic", r"\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF"),
    ("hebrew", r"\u0590-\u05FF"),
    ("cyrillic", r"\u0400-\u04FF\u0500-\u052F"),
    ("greek", r"\u0370-\u03FF\u1F00-\u1FFF"),
    ("devanagari", r"\u0900-\u097F"),
    ("bengali", r"\u0980-\u09FF"),
    ("tamil", r"\u0B80-\u0BFF"),
    ("telugu", r"\u0C00-\u0C7F"),
    ("kannada", r"\u0C80-\u0CFF"),
    ("malayalam", r"\u0D00-\u0D7F"),
    ("gujarati", r"\u0A80-\u0AFF"),
    ("gurmukhi", r"\u0A00-\u0A7F"),
    ("thai", r"\u0E00-\u0E7F"),
    ("lao", r"\u0E80-\u0EFF"),
    ("khmer", r"\u1780-\u17FF"),
    ("myanmar", r"\u1000-\u109F"),
    ("georgian", r"\u10A0-\u10FF"),
    ("armenian", r"\u0530-\u058F"),
    ("ethiopic", r"\u1200-\u137F"),
    ("mongolian", r"\u1800-\u18AF"),
    ("tibetan", r"\u0F00-\u0FFF"),
    ("sinhala", r"\u0D80-\u0DFF"),
    ("han", r"\u3400-\u9FFF\uF900-\uFAFF"),
    ("hiragana", r"\u3040-\u309F"),
    ("katakana", r"\u30A0-\u30FF"),
    ("hangul", r"\uAC00-\uD7AF\u1100-\u11FF"),
    ("common", r"\u2000-\u206F\u00A0-\u00BF"),
)
_CP_RE = re.compile(r"\\u([0-9A-Fa-f]{4})(?:-\\u([0-9A-Fa-f]{4}))?")


def _class_regex(fragment: str) -> re.Pattern[str]:
    """Turn a GBNF fragment like '\\u0600-\\u06FF' into a python char class."""
    pieces: list[str] = []
    for lo, hi in _CP_RE.findall(fragment):
        if hi:
            pieces.append(f"{chr(int(lo, 16))}-{chr(int(hi, 16))}")
        else:
            pieces.append(re.escape(chr(int(lo, 16))))
    return re.compile("[" + "".join(pieces) + "]")


_SCRIPT_RE = {name: _class_regex(frag) for name, frag in _SCRIPT_BLOCKS}

_ALWAYS_BLOCKS = ("latin", "common")


def detect_scripts(text: str) -> list[str]:
    """Return the script blocks present in ``text``, strongest first."""
    if _core is not None:
        return list(_core.detect_scripts(text))
    found: list[tuple[int, str]] = []
    sanitized = "".join(ch for ch in (text or "") if ord(ch) < 0x110000)
    for name, pattern in _SCRIPT_RE.items():
        if name in _ALWAYS_BLOCKS:
            continue
        count = len(pattern.findall(sanitized))
        if count:
            found.append((count, name))
    found.sort(reverse=True)
    return [name for _, name in found]


def language_grammar(text: str) -> str | None:
    """Build a GBNF grammar that allows only the scripts in ``text``.

    Latin is always allowed (numbers, code words, names, punctuation), so a
    Persian-only answer can keep "CPU" and a Russian one can keep "API".
    Returns None when the text has no non-Latin script, i.e. plain English,
    where a lock would only add risk. The strongest script decides: a
    Persian sentence with one stray Latin word still locks to Persian.
    """
    scripts = detect_scripts(text)
    if not scripts:
        return None
    allowed = [name for name, _ in _SCRIPT_BLOCKS if name in _ALWAYS_BLOCKS or name == scripts[0]]
    frag = "".join(dict(_SCRIPT_BLOCKS)[name] for name in allowed)
    return 'root ::= char*\nchar ::= [' + frag + '\\n\\t]'


_TRUNCATED = "\n...[truncated to fit the context budget]"


def has_rtl(text: str) -> bool:
    if _core is not None:
        return bool(_core.has_rtl(text or ""))
    return bool(_RTL_RE.search(text or ""))


def message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def last_user_text(messages: list[Json]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return message_text(message.get("content"))
    return ""


def _truncate_message(message: Json, limit: int) -> Json:
    """Copy one message and cut its text, keeping image parts unchanged."""
    content = message.get("content")
    if isinstance(content, str):
        if limit <= 0:
            return {**message, "content": _TRUNCATED.strip()}
        return {**message, "content": content[:limit] + _TRUNCATED}
    if isinstance(content, list):
        out: list[Any] = []
        left = max(limit, 0)
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "text":
                out.append(part)
                continue
            text = str(part.get("text", ""))
            if left <= 0:
                continue
            out.append({**part, "text": text[:left]})
            left -= len(text[:left])
        return {**message, "content": out}
    return message


def trim_messages(messages: list[Json], max_chars: int) -> list[Json]:
    """Keep system messages and the newest turns inside a character budget.

    The system prompt is never cut. Old history is dropped from the front. If the
    newest user message alone is too large, its text is cut and marked as truncated.
    This keeps the model's context small and protects TTFT on low-memory machines.
    """
    if max_chars <= 0 or not messages:
        return messages
    system = [m for m in messages if m.get("role") == "system"]
    rest = [m for m in messages if m.get("role") != "system"]
    used = sum(len(message_text(m.get("content"))) for m in system)
    budget = max(max_chars - used, 0)
    kept: list[Json] = []
    for message in reversed(rest):
        size = len(message_text(message.get("content")))
        if size > budget:
            if not kept:
                kept.append(_truncate_message(message, budget))
            break
        kept.append(message)
        budget -= size
    kept.reverse()
    return system + kept


# Persian and code sit near 2 characters per token, English near 4. The low value
# keeps a dense script inside a small window instead of overflowing it.
CHARS_PER_TOKEN = 2


def context_budget_chars(
    max_context_chars: int, context_tokens: int, max_tokens: Any = None
) -> int:
    """Character budget for one request, from the config cap and the model window.

    Returns 0 when no budget applies, which keeps trim_request a no-op. A backend
    window is reduced by the tokens this reply may use, so the answer itself can
    never push the request past the window.
    """
    budgets: list[int] = []
    if max_context_chars > 0:
        budgets.append(max_context_chars)
    if context_tokens > 0:
        try:
            reserve = int(max_tokens) if max_tokens is not None else 256
        except (TypeError, ValueError):
            reserve = 256
        window = max(context_tokens - max(reserve, 1), 256)
        budgets.append(window * CHARS_PER_TOKEN)
    return min(budgets) if budgets else 0


def trim_request(body: Json, max_chars: int) -> tuple[Json, bool]:
    """Return a copy of a chat request with trimmed messages and a changed flag."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return body, False
    original = [m for m in messages if isinstance(m, dict)]
    trimmed = trim_messages(original, max_chars)
    if len(trimmed) == len(original) and all(
        len(message_text(a.get("content"))) == len(message_text(b.get("content")))
        for a, b in zip(trimmed, original, strict=False)
    ):
        return body, False
    return {**body, "messages": trimmed}, True


def _cacheable(body: Json) -> bool:
    if body.get("stream") or body.get("tools") or body.get("cache") is False:
        return False
    try:
        temperature = float(body.get("temperature", 1.0))
    except (TypeError, ValueError):
        return False
    # Only explicit zero-temperature calls are safe to reuse. A fixed seed with
    # temperature > 0 makes the gateway cache return a stale answer on a repeat
    # (measured: the Fibonacci ask returned a 3-token cached greeting). Streaming
    # chat never reaches here because stream=True is rejected above.
    if temperature != 0.0:
        return False
    for message in body.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == "image_url" for part in content
        ):
            return False
    return True


def cache_key(body: Json) -> str | None:
    if not _cacheable(body):
        return None
    material = {k: v for k, v in body.items() if k != "cache"}
    raw = json.dumps(material, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ResponseCache:
    """Small in-memory LRU for deterministic (low-temperature) completions."""

    def __init__(self, ttl_s: float = 300.0, max_entries: int = 128) -> None:
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._items: OrderedDict[str, tuple[float, Json, str]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.stores = 0

    def get(self, key: str) -> tuple[Json, str] | None:
        item = self._items.get(key)
        if item is None:
            self.misses += 1
            return None
        expires, payload, backend = item
        if expires < time.monotonic():
            del self._items[key]
            self.misses += 1
            return None
        self._items.move_to_end(key)
        self.hits += 1
        return payload, backend

    def __len__(self) -> int:
        return len(self._items)

    def put(self, key: str, payload: Json, backend: str) -> None:
        if self.max_entries <= 0 or self.ttl_s <= 0:
            return
        self._items[key] = (time.monotonic() + self.ttl_s, payload, backend)
        self._items.move_to_end(key)
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)
        self.stores += 1


@dataclass(slots=True)
class OptimizedPrompt:
    prompt: str
    notes: list[str]
    language: str
    original_chars: int

    def to_dict(self) -> Json:
        return {
            "prompt": self.prompt,
            "notes": self.notes,
            "language": self.language,
            "original_chars": self.original_chars,
            "optimized_chars": len(self.prompt),
        }


_STYLES: dict[str, tuple[str, list[str]]] = {
    "concise": (
        "Give the shortest answer that fully solves the task. Use at most six bullet points.",
        ["Answer first, then details.", "Keep only useful words."],
    ),
    "detailed": (
        "Give a complete answer with a short summary first, then the details and edge cases.",
        ["Summary first.", "Explain trade-offs."],
    ),
    "code": (
        "Return runnable code in a fenced block, then a short explanation and one test example.",
        ["Code first.", "Include a test example."],
    ),
    "analysis": (
        "State the conclusion first, then the key reasons and the main risk.",
        ["Conclusion first.", "Separate facts from assumptions."],
    ),
    "balanced": (
        "Answer clearly and directly. Use Markdown headings, lists, tables or fenced "
        "code only when they help.",
        ["Direct answer.", "Use structure only when it helps."],
    ),
}


def optimize_prompt(
    prompt: str, style: str = "balanced", language: str = "auto"
) -> OptimizedPrompt:
    """Turn a short request into a structured prompt without changing its intent.

    This is rule-based on purpose: it is instant, offline and deterministic. It does
    not invent facts, and it never sends the user's text to another service.
    """
    clean = _SPACE_RE.sub(" ", (prompt or "").strip())
    clean = re.sub(r"\n{3,}", "\n\n", clean)
    if not clean:
        raise ValueError("prompt is empty")
    style = style if style in _STYLES else "balanced"
    language = "fa" if language == "auto" and has_rtl(clean) else language
    style_rule, style_notes = _STYLES[style]

    lang_rule = (
        "Reply in Persian (فارسی) only. Use natural, simple Persian with short "
        "sentences and common words. Correct punctuation. If a word is not "
        "certain, write the English word instead of inventing one. Never mix "
        "characters from other scripts (no Chinese, Cyrillic or stray Arabic) "
        "inside a Persian sentence. Keep code, URLs, names and numbers exactly."
        if language == "fa" or (language == "auto" and has_rtl(clean))
        else "Reply in the same language as the task. Do not switch languages."
    )
    lines = [
        "Task:",
        clean,
        "",
        "Rules:",
        "- " + lang_rule,
        "- Be accurate. If a fact is missing or uncertain, say so. Never invent facts.",
        "- " + style_rule,
        "- If the request is ambiguous, ask one short question before guessing.",
        "- Keep names, numbers, code and URLs exactly as written.",
        "",
        "Output:",
        "- Put the answer first. Do not repeat the task.",
        "- Use Markdown for headings, lists, tables and code fences when they help.",
    ]
    notes = [
        "Added a clear task and output section.",
        "Added a language rule.",
        "Added an accuracy rule.",
        *style_notes,
    ]
    return OptimizedPrompt("\n".join(lines), notes, language, len(clean))
