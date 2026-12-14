"""Small, dependency-free web search for the local assistant.

The gateway asks DuckDuckGo's HTML endpoint for results. It parses titles, links and
snippets with the standard library only. The model then answers from those snippets
and cites the links. No API key and no extra package are needed.
"""

from __future__ import annotations

import html
import re
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx

Json = dict[str, Any]

_ANCHOR_RE = re.compile(r"<a\b([^>]*)>(.*?)</a>", re.S)
_HREF_RE = re.compile(r'href=["\']([^"\']+)["\']', re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")
_BLOCK_SPLIT_RE = re.compile(r'<div class="result\b', re.I)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.8,fa;q=0.6",
}

_ENDPOINTS = ("https://html.duckduckgo.com/html/", "https://lite.duckduckgo.com/lite/")


def _clean(text: str) -> str:
    text = re.sub(r"<(script|style)\b.*?</\1>", " ", text, flags=re.S | re.I)
    text = _TAG_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", html.unescape(text)).strip()


def _real_url(href: str) -> str:
    href = html.unescape(href).strip()
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg")
        if target:
            return unquote(target[0])
    return href


def _anchor(block: str, class_name: str) -> tuple[str, str] | None:
    for attrs, body in _ANCHOR_RE.findall(block):
        if class_name not in attrs:
            continue
        match = _HREF_RE.search(attrs)
        if match:
            return _real_url(match.group(1)), _clean(body)
    return None


def _text_anchor(block: str, class_name: str) -> str:
    for attrs, body in _ANCHOR_RE.findall(block):
        if class_name in attrs:
            return _clean(body)
    return ""


def parse_results(page: str, limit: int = 5) -> list[Json]:
    """Extract result title, URL and snippet from a DuckDuckGo HTML page."""
    results: list[Json] = []
    seen: set[str] = set()
    for block in _BLOCK_SPLIT_RE.split(page)[1:]:
        link = _anchor(block, "result__a")
        if not link:
            continue
        url, title = link
        if not title or not url.startswith(("http://", "https://")) or url in seen:
            continue
        snippet = _text_anchor(block, "result__snippet")
        seen.add(url)
        results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= limit:
            break
    return results


async def search_web(
    client: httpx.AsyncClient, query: str, limit: int = 5, timeout_s: float = 10.0
) -> list[Json]:
    """Search the web and return up to ``limit`` results. Raises on network failure."""
    query = _SPACE_RE.sub(" ", (query or "").strip())
    if not query:
        raise ValueError("query is empty")
    limit = max(1, min(int(limit), 8))
    last_error: Exception | None = None
    for endpoint in _ENDPOINTS:
        try:
            response = await client.get(
                endpoint, params={"q": query}, headers=_HEADERS, timeout=timeout_s
            )
            response.raise_for_status()
            results = parse_results(response.text, limit)
            if results:
                return results
        except (httpx.HTTPError, ValueError) as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    return []


def results_as_context(results: list[Json]) -> str:
    """Format search results for a system prompt."""
    lines = []
    for index, item in enumerate(results, 1):
        lines.append(
            f"[{index}] {item.get('title', '')}\n"
            f"URL: {item.get('url', '')}\n"
            f"{item.get('snippet', '')}"
        )
    return "\n\n".join(lines)
