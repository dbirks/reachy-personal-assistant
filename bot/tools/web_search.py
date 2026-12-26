"""Keyless web search helpers for background reasoning jobs."""

from __future__ import annotations

import html
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import parse_qs, quote, urlsplit

import httpx

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = "ReachyPersonalAssistant/0.1 (https://github.com/dbirks/reachy-personal-assistant)"


@dataclass
class SearchResult:
    """One normalized search result."""

    title: str
    snippet: str
    url: str
    source: str


class _DuckDuckGoHTMLParser(HTMLParser):
    """Extract DuckDuckGo result titles, snippets, and redirect targets."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[dict[str, str]] = []
        self._current: dict[str, str] | None = None
        self._capture: str | None = None
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())
        if tag == "a" and "result__a" in classes:
            self._current = {"url": attributes.get("href") or "", "title": "", "snippet": ""}
            self.items.append(self._current)
            self._capture = "title"
            self._parts = []
        elif self._current is not None and "result__snippet" in classes:
            self._capture = "snippet"
            self._parts = []

    def handle_data(self, data: str) -> None:
        if self._capture is not None:
            self._parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._capture == "title" and tag == "a" and self._current is not None:
            self._current["title"] = "".join(self._parts).strip()
            self._capture = None
        elif self._capture == "snippet" and tag in {"a", "div"} and self._current is not None:
            self._current["snippet"] = "".join(self._parts).strip()
            self._capture = None


def _clean_text(value: object, limit: int = 300) -> str:
    text = html.unescape(str(value or ""))
    text = html.unescape(re.sub(r"<[^>]*>", " ", text))
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        return text[: max(0, limit - 1)].rstrip() + "…"
    return text


def _duckduckgo_url(href: str) -> str:
    if href.startswith("//"):
        href = "https:" + href
    target = parse_qs(urlsplit(href).query).get("uddg", [href])[0]
    return html.unescape(target)


def _parse_duckduckgo_html(body: str, limit: int) -> list[SearchResult]:
    parser = _DuckDuckGoHTMLParser()
    parser.feed(body)
    results = []
    for item in parser.items:
        if not item["title"]:
            continue
        results.append(
            SearchResult(
                title=_clean_text(item["title"], 160),
                snippet=_clean_text(item["snippet"]),
                url=_duckduckgo_url(item["url"]),
                source="DuckDuckGo",
            )
        )
        if len(results) >= limit:
            break
    return results


def _parse_duckduckgo_json(payload: object, limit: int) -> list[SearchResult]:
    """Normalize Instant Answer topics when a mock or proxy returns JSON."""
    if not isinstance(payload, dict):
        return []
    topics: list[dict[str, object]] = []
    if payload.get("AbstractText") and payload.get("AbstractURL"):
        topics.append({"Text": payload["AbstractText"], "FirstURL": payload["AbstractURL"]})
    for key in ("RelatedTopics", "Results"):
        values = payload.get(key) or []
        if isinstance(values, list):
            topics.extend(value for value in values if isinstance(value, dict))
    results = []
    for topic in topics:
        nested = topic.get("Topics")
        if isinstance(nested, list):
            topics.extend(value for value in nested if isinstance(value, dict))
            continue
        text = str(topic.get("Text") or topic.get("Name") or "").strip()
        url = str(topic.get("FirstURL") or topic.get("URL") or "").strip()
        if not text or not url:
            continue
        title = text.split(" - ", 1)[0] or "DuckDuckGo result"
        results.append(
            SearchResult(_clean_text(title, 160), _clean_text(text), url, "DuckDuckGo")
        )
        if len(results) >= limit:
            break
    return results


async def _wikipedia_search(
    client: httpx.AsyncClient, query: str, limit: int, timeout_s: float
) -> list[SearchResult]:
    response = await client.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "list": "search", "srsearch": query, "format": "json"},
        headers={"User-Agent": DEFAULT_USER_AGENT},
        timeout=timeout_s,
    )
    response.raise_for_status()
    payload = response.json()
    entries = payload.get("query", {}).get("search", [])
    results = []
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("title"):
            continue
        title = str(entry["title"])
        page_id = entry.get("pageid")
        url = (
            f"https://en.wikipedia.org/?curid={page_id}"
            if page_id is not None
            else "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))
        )
        results.append(
            SearchResult(
                title=_clean_text(title, 160),
                snippet=_clean_text(entry.get("snippet", "")),
                url=url,
                source="Wikipedia",
            )
        )
        if len(results) >= limit:
            break
    return results


async def _duckduckgo_search(
    client: httpx.AsyncClient, query: str, limit: int, timeout_s: float
) -> list[SearchResult]:
    response = await client.post(
        "https://html.duckduckgo.com/html/",
        data={"q": query},
        headers={"User-Agent": DEFAULT_USER_AGENT},
        timeout=timeout_s,
    )
    response.raise_for_status()
    body = response.text
    if body.lstrip().startswith(("{", "[")):
        try:
            results = _parse_duckduckgo_json(response.json(), limit)
        except (ValueError, TypeError):
            results = []
        if results:
            return results
    return _parse_duckduckgo_html(body, limit)


async def async_web_search(
    query: str,
    *,
    max_results: int = 4,
    timeout_s: float = 10.0,
    http_client: httpx.AsyncClient | None = None,
) -> list[SearchResult]:
    """Search without credentials, falling back to Wikipedia on failure."""
    limit = max(0, int(max_results))
    if not query.strip() or limit == 0:
        return []

    async def search(client: httpx.AsyncClient) -> list[SearchResult]:
        try:
            results = await _duckduckgo_search(client, query, limit, timeout_s)
            if results:
                return results
        except Exception as exc:
            logger.warning("DuckDuckGo search failed; trying Wikipedia: %s", exc)
        try:
            return await _wikipedia_search(client, query, limit, timeout_s)
        except Exception as exc:
            logger.warning("Wikipedia search failed: %s", exc)
            return []

    if http_client is not None:
        return await search(http_client)
    try:
        async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
            return await search(client)
    except Exception as exc:
        logger.warning("Web search failed: %s", exc)
        return []


def format_search_results(results: Sequence[SearchResult]) -> str:
    """Format tool output for the reasoning model, not for speech."""
    if not results:
        return "No web results found."
    return "\n".join(
        f"- {result.title}: {result.snippet} ({result.url})" for result in results
    )
