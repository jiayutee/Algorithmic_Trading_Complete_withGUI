from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import re
import xml.etree.ElementTree as ET
import os
import time
import random

import pandas as pd
import requests
from bs4 import BeautifulSoup

from core.logger import logger


# ---------------------------------------------------------------------------
# Fetch outcome classification constants
# ---------------------------------------------------------------------------
# Returned by fetch_classified() and stored in the health registry's
# last_status field so callers can distinguish *why* a source returned empty.
#
# Circuit-breaker treatment:
#   ok, ok_empty  → NOT a failure
#   rate_limited, auth_failed, parse_error, timeout, error → failure

OUTCOME_OK = "ok"                   # items delivered
OUTCOME_OK_EMPTY = "ok_empty"       # valid response, legitimately no results
OUTCOME_RATE_LIMITED = "rate_limited"   # HTTP 429
OUTCOME_AUTH_FAILED = "auth_failed"     # HTTP 401/403 or missing/invalid key
OUTCOME_PARSE_ERROR = "parse_error"     # unparseable payload (bad JSON/XML)
OUTCOME_TIMEOUT = "timeout"             # network or HTTP read timeout
OUTCOME_ERROR = "error"                 # other / unclassified


def _classify_http_status(status_code: int) -> str:
    """Map an HTTP status code to a fetch outcome classification."""
    if status_code == 429:
        return OUTCOME_RATE_LIMITED
    if status_code in (401, 403):
        return OUTCOME_AUTH_FAILED
    return OUTCOME_ERROR


TRACKING_PARAMS = {
    "cmpid",
    "fbclid",
    "gclid",
    "icid",
    "mc_cid",
    "mc_eid",
    "ref",
    "utm_campaign",
    "utm_content",
    "utm_medium",
    "utm_source",
    "utm_term",
}


@dataclass
class NewsItem:
    datetime_utc: datetime
    source: str
    headline: str
    url: str = ""
    summary: str = ""
    content: str = ""
    language: str = "en"
    tickers: list[str] = field(default_factory=list)
    entities: list[dict[str, Any]] = field(default_factory=list)
    event_type: str = "general"
    sentiment: dict[str, float] = field(default_factory=dict)
    impact_score: float = 0.0
    source_reliability: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)
    # True when the provider gave no publication date and datetime_utc is just the fetch time (DuckDuckGo always).
    pub_time_is_fetch_time: bool = False


def canonicalize_url(url: str) -> str:
    if not url:
        return ""

    parts = urlsplit(url)
    filtered_query = [(key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True) if key.lower() not in TRACKING_PARAMS]
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, urlencode(filtered_query), ""))


def coerce_datetime(value: Any) -> datetime:
    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(timestamp):
        return datetime.now(timezone.utc)
    return timestamp.to_pydatetime()


def has_usable_datetime(value: Any) -> bool:
    """False when the provider gave nothing coerce_datetime() could parse (it would silently substitute 'now')."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return False
    return not pd.isna(pd.to_datetime(value, utc=True, errors="coerce"))


def request_with_retries(session: requests.Session, method: str, url: str, **kwargs):
    """Make an HTTP request with exponential backoff retries.

    Returns a `requests.Response` on success or `None` on final failure.
    On HTTP 429 (Too Many Requests), uses an aggressive backoff:
        min(2^attempt * 0.5 + random(0, 0.5), 30) seconds
    On other errors, uses the standard factor-based backoff.

    Environment variables:
    - NEWS_FETCH_MAX_RETRIES (default 3)
    - NEWS_FETCH_BACKOFF_FACTOR (default 0.5)
    """
    try:
        max_retries = int(os.getenv("NEWS_FETCH_MAX_RETRIES", "3"))
    except Exception:
        max_retries = 3
    try:
        backoff_factor = float(os.getenv("NEWS_FETCH_BACKOFF_FACTOR", "0.5"))
    except Exception:
        backoff_factor = 0.5

    attempt = 0
    while attempt < max_retries:
        attempt += 1
        try:
            resp = session.request(method, url, **kwargs)
            if resp.status_code == 429:
                if attempt >= max_retries:
                    logger.warning("HTTP %s %s rate-limited (429) after %s attempts; giving up", method.upper(), url, attempt)
                    return None
                # Aggressive backoff for 429: min(2^attempt * 0.5 + jitter, 30)
                sleep_time = min(2 ** attempt * 0.5 + random.uniform(0, 0.5), 30)
                logger.warning("HTTP 429 from %s (attempt %s/%s); backing off %.1fs", url, attempt, max_retries, sleep_time)
                time.sleep(sleep_time)
                continue
            resp.raise_for_status()
            return resp
        except requests.exceptions.HTTPError:
            # raise_for_status() fired for non-429 HTTP errors
            if attempt >= max_retries:
                logger.warning("HTTP %s %s failed after %s attempts", method.upper(), url, attempt)
                return None
            sleep_time = backoff_factor * (2 ** (attempt - 1))
            jitter = random.uniform(0, backoff_factor)
            time.sleep(sleep_time + jitter)
            continue
        except Exception as exc:
            if attempt >= max_retries:
                logger.warning("HTTP %s %s failed after %s attempts: %s", method.upper(), url, attempt, exc)
                return None
            # Exponential backoff with jitter
            sleep_time = backoff_factor * (2 ** (attempt - 1))
            jitter = random.uniform(0, backoff_factor)
            time.sleep(sleep_time + jitter)
            continue


def request_with_outcome(
    session: requests.Session, method: str, url: str, **kwargs
) -> tuple[requests.Response | None, str]:
    """Like request_with_retries but also returns a failure-class string.

    Returns ``(response, outcome)`` where ``outcome`` is one of the ``OUTCOME_*``
    constants.  When ``response`` is not ``None`` the caller should treat the
    outcome as ``OUTCOME_OK`` (whether it is ok vs ok_empty depends on the parsed
    payload).  On all final-failure paths the response is ``None``.

    Key differences from request_with_retries:
    - HTTP 401/403 → OUTCOME_AUTH_FAILED (not retried)
    - HTTP 429     → OUTCOME_RATE_LIMITED (retried with backoff, then gives up)
    - Timeout      → OUTCOME_TIMEOUT
    - Other errors → OUTCOME_ERROR
    """
    try:
        max_retries = int(os.getenv("NEWS_FETCH_MAX_RETRIES", "3"))
    except Exception:
        max_retries = 3
    try:
        backoff_factor = float(os.getenv("NEWS_FETCH_BACKOFF_FACTOR", "0.5"))
    except Exception:
        backoff_factor = 0.5

    last_outcome: str = OUTCOME_ERROR
    attempt = 0
    while attempt < max_retries:
        attempt += 1
        try:
            resp = session.request(method, url, **kwargs)
            if resp.status_code == 429:
                last_outcome = OUTCOME_RATE_LIMITED
                if attempt >= max_retries:
                    logger.warning("HTTP %s rate-limited (429) after %s attempts; giving up", method.upper(), attempt)
                    return None, OUTCOME_RATE_LIMITED
                sleep_time = min(2 ** attempt * 0.5 + random.uniform(0, 0.5), 30)
                logger.warning("HTTP 429 (attempt %s/%s); backing off %.1fs", attempt, max_retries, sleep_time)
                time.sleep(sleep_time)
                continue
            if resp.status_code in (401, 403):
                # Auth errors are deterministic — do not retry
                logger.warning("HTTP %s auth failed (%s)", method.upper(), resp.status_code)
                return None, OUTCOME_AUTH_FAILED
            resp.raise_for_status()
            return resp, OUTCOME_OK
        except requests.exceptions.Timeout:
            last_outcome = OUTCOME_TIMEOUT
            if attempt >= max_retries:
                logger.warning("HTTP %s timed out after %s attempts", method.upper(), attempt)
                return None, OUTCOME_TIMEOUT
            time.sleep(backoff_factor * (2 ** (attempt - 1)))
            continue
        except requests.exceptions.HTTPError as exc:
            code = exc.response.status_code if exc.response is not None else 0
            last_outcome = _classify_http_status(code) if code else OUTCOME_ERROR
            if attempt >= max_retries:
                logger.warning("HTTP %s failed after %s attempts (status %s)", method.upper(), attempt, code)
                return None, last_outcome
            time.sleep(backoff_factor * (2 ** (attempt - 1)) + random.uniform(0, backoff_factor))
            continue
        except Exception as exc:
            last_outcome = OUTCOME_ERROR
            if attempt >= max_retries:
                logger.warning("HTTP %s failed after %s attempts: %s", method.upper(), attempt, type(exc).__name__)
                return None, OUTCOME_ERROR
            time.sleep(backoff_factor * (2 ** (attempt - 1)) + random.uniform(0, backoff_factor))
            continue
    return None, last_outcome


def normalize_query(query: str) -> str:
    return re.sub(r"\s+", " ", query or "").strip()


class BaseNewsSource:
    name = "base"
    reliability = 0.5
    # "text": free-text search engines (Brave, DuckDuckGo, GDELT, RSS filters) -- search by NAME ("Bitcoin").
    # "ticker": ticker-based data APIs (OpenBB/yfinance) -- must be given the symbol ("BTCUSDT"), not a name.
    query_style = "text"

    def fetch(self, query: str, limit: int = 50) -> list[NewsItem]:
        raise NotImplementedError

    def fetch_classified(self, query: str, limit: int = 50) -> tuple[list[NewsItem], str]:
        """Fetch news items and return a failure-class string alongside the results.

        Returns ``(items, outcome)`` where ``outcome`` is one of the ``OUTCOME_*``
        constants defined in this module:
          - ``ok``          — items delivered
          - ``ok_empty``    — valid response, no results (not a circuit-breaker failure)
          - ``rate_limited``— HTTP 429
          - ``auth_failed`` — HTTP 401/403 or missing/invalid key
          - ``parse_error`` — unparseable payload (JSON/XML schema change)
          - ``timeout``     — network timeout
          - ``error``       — other / unclassified

        Subclasses that do network I/O override this method to provide accurate
        classification.  This default implementation wraps ``fetch()`` so that
        third-party adapters that only override ``fetch()`` remain compatible.
        Exceptions from ``fetch()`` are caught and classified as ``error``.
        """
        try:
            items = self.fetch(query, limit)
            return list(items or []), (OUTCOME_OK if items else OUTCOME_OK_EMPTY)
        except Exception:
            return [], OUTCOME_ERROR


class NewsApiSource(BaseNewsSource):
    name = "newsapi"
    reliability = 0.9

    def __init__(self, api_key: str | None = None, session: requests.Session | None = None):
        self.api_key = api_key or ""
        self.session = session or requests.Session()

    def fetch_classified(self, query: str, limit: int = 50) -> tuple[list[NewsItem], str]:
        if not self.api_key:
            return [], OUTCOME_AUTH_FAILED

        params = {
            "q": normalize_query(query),
            "language": "en",
            "pageSize": min(limit, 100),
            "sortBy": "publishedAt",
        }
        # Prefer the newer X-Api-Key header, but fall back to Authorization for
        # older setups. Use request_with_outcome for both attempts.
        headers = {"X-Api-Key": self.api_key}
        try:
            response, outcome = request_with_outcome(
                self.session, "get", "https://newsapi.org/v2/everything",
                params=params, headers=headers, timeout=20,
            )
            if response is None:
                # Auth failure is deterministic — do not retry with other header
                if outcome == OUTCOME_AUTH_FAILED:
                    return [], OUTCOME_AUTH_FAILED
                logger.info("NewsAPI fetch: X-Api-Key attempt failed (%s), trying Authorization fallback", outcome)
                response, outcome = request_with_outcome(
                    self.session, "get", "https://newsapi.org/v2/everything",
                    params=params, headers={"Authorization": self.api_key}, timeout=20,
                )
                if response is None:
                    return [], outcome
            try:
                payload = response.json()
            except ValueError:
                return [], OUTCOME_PARSE_ERROR
        except Exception:
            return [], OUTCOME_ERROR

        articles = payload.get("articles", []) or []
        items: list[NewsItem] = []
        for article in articles[:limit]:
            items.append(
                NewsItem(
                    datetime_utc=coerce_datetime(article.get("publishedAt")),
                    source=(article.get("source") or {}).get("name") or self.name,
                    headline=article.get("title") or "",
                    url=article.get("url") or "",
                    summary=article.get("description") or "",
                    content=article.get("content") or "",
                    language=article.get("language") or "en",
                    metadata={"source_api": self.name},
                    source_reliability=self.reliability,
                )
            )
        return items, (OUTCOME_OK if items else OUTCOME_OK_EMPTY)

    def fetch(self, query: str, limit: int = 50) -> list[NewsItem]:
        return self.fetch_classified(query, limit)[0]


class GDELTSource(BaseNewsSource):
    name = "gdelt"
    reliability = 0.75
    # GDELT enforces 1 request per 5 seconds across the API
    _MIN_INTERVAL = 6.0
    _last_call: float = 0.0

    def __init__(self, session: requests.Session | None = None):
        self.session = session or requests.Session()

    def fetch_classified(self, query: str, limit: int = 50) -> tuple[list[NewsItem], str]:
        import time as _time
        elapsed = _time.monotonic() - GDELTSource._last_call
        if elapsed < self._MIN_INTERVAL:
            _time.sleep(self._MIN_INTERVAL - elapsed)
        GDELTSource._last_call = _time.monotonic()

        params = {
            "query": normalize_query(query),
            "mode": "ArtList",
            "format": "json",
            "sort": "HybridRel",
            # Cap at 25 to reduce load on the GDELT API and lower 429 risk
            "maxrecords": min(limit, 25),
        }
        try:
            response, outcome = request_with_outcome(
                self.session, "get", "https://api.gdeltproject.org/api/v2/doc/doc",
                params=params, timeout=20,
            )
            if response is None:
                return [], outcome
            try:
                payload = response.json()
            except ValueError:
                return [], OUTCOME_PARSE_ERROR
        except Exception:
            return [], OUTCOME_ERROR

        article_candidates = (
            payload.get("articles")
            or payload.get("result", {}).get("articles")
            or payload.get("records")
            or []
        )
        items: list[NewsItem] = []
        for article in article_candidates[:limit]:
            items.append(
                NewsItem(
                    datetime_utc=coerce_datetime(
                        article.get("seendate") or article.get("datetime")
                        or article.get("date") or article.get("pubDate")
                    ),
                    source=article.get("sourceCountry") or article.get("domain") or self.name,
                    headline=article.get("title") or article.get("headline") or "",
                    url=article.get("url") or article.get("link") or "",
                    summary=article.get("snippet") or article.get("description") or "",
                    content=article.get("content") or "",
                    language=article.get("language") or "en",
                    metadata={"source_api": self.name, "domain": article.get("domain")},
                    source_reliability=self.reliability,
                )
            )
        return items, (OUTCOME_OK if items else OUTCOME_OK_EMPTY)

    def fetch(self, query: str, limit: int = 50) -> list[NewsItem]:
        return self.fetch_classified(query, limit)[0]


class EventRegistrySource(BaseNewsSource):
    name = "eventregistry"
    reliability = 0.82

    def __init__(self, api_key: str | None = None, session: requests.Session | None = None):
        self.api_key = api_key or ""
        self.session = session or requests.Session()

    def fetch_classified(self, query: str, limit: int = 50) -> tuple[list[NewsItem], str]:
        if not self.api_key:
            return [], OUTCOME_AUTH_FAILED

        body = {
            "apiKey": self.api_key,
            "keyword": normalize_query(query),
            "articlesSortBy": "date",
            "articlesCount": min(limit, 100),
            "includeArticleBody": False,
            "lang": ["eng"],
        }
        try:
            response, outcome = request_with_outcome(
                self.session, "post",
                "https://eventregistry.org/api/v1/article/getArticles",
                json=body, timeout=25,
            )
            if response is None:
                return [], outcome
            try:
                payload = response.json()
            except ValueError:
                return [], OUTCOME_PARSE_ERROR
        except Exception:
            return [], OUTCOME_ERROR

        # Defensive extraction — EventRegistry nests results under articles.results;
        # some responses have an additional level of nesting.  Avoid calling .get()
        # on a non-dict value when the key exists but holds an empty list.
        _articles = payload.get("articles") or {}
        if isinstance(_articles, dict):
            article_candidates = _articles.get("results") or []
            if not article_candidates:
                _nested = _articles.get("results")
                if isinstance(_nested, dict):
                    article_candidates = _nested.get("results") or []
        else:
            article_candidates = []
        if not article_candidates:
            article_candidates = payload.get("results") or []
        items: list[NewsItem] = []
        for article in article_candidates[:limit]:
            source = article.get("source") or {}
            items.append(
                NewsItem(
                    datetime_utc=coerce_datetime(
                        article.get("dateTimePub") or article.get("date") or article.get("publishedAt")
                    ),
                    source=source.get("title") or source.get("name") or self.name,
                    headline=article.get("title") or article.get("headline") or "",
                    url=article.get("url") or "",
                    summary=article.get("body") or article.get("summary") or article.get("description") or "",
                    content=article.get("body") or "",
                    language=article.get("lang") or article.get("language") or "en",
                    metadata={"source_api": self.name, "uri": article.get("uri")},
                    source_reliability=self.reliability,
                )
            )
        return items, (OUTCOME_OK if items else OUTCOME_OK_EMPTY)

    def fetch(self, query: str, limit: int = 50) -> list[NewsItem]:
        return self.fetch_classified(query, limit)[0]


class BraveSearchSource(BaseNewsSource):
    name = "brave"
    reliability = 0.86

    def __init__(self, api_key: str | None = None, session: requests.Session | None = None):
        self.api_key = api_key or ""
        self.session = session or requests.Session()

    @staticmethod
    def _result_text(result: dict[str, Any]) -> str:
        parts = [
            result.get("title") or "",
            result.get("description") or result.get("snippet") or "",
        ]
        extra_snippets = result.get("extra_snippets") or result.get("extraSnippets") or []
        if isinstance(extra_snippets, list):
            parts.extend([snippet for snippet in extra_snippets if isinstance(snippet, str)])
        return " ".join(part.strip() for part in parts if part).strip()

    def _fetch_endpoint_classified(
        self, endpoint: str, query: str, limit: int
    ) -> tuple[list[dict[str, Any]], str]:
        """Fetch one Brave endpoint and return (raw_results, outcome_class)."""
        if not self.api_key:
            return [], OUTCOME_AUTH_FAILED
        params = {
            "q": normalize_query(query),
            "count": min(limit, 20),
            "search_lang": "en",
            "country": "us",
            "safesearch": "off",
        }
        headers = {
            "X-Subscription-Token": self.api_key,
            "Accept": "application/json",
        }
        response, outcome = request_with_outcome(
            self.session, "get", endpoint, params=params, headers=headers, timeout=20,
        )
        if response is None:
            return [], outcome
        try:
            payload = response.json()
        except ValueError:
            return [], OUTCOME_PARSE_ERROR
        results = (
            payload.get("results")
            or payload.get("web", {}).get("results")
            or payload.get("news", {}).get("results")
            or []
        )
        if isinstance(results, list):
            filtered = [r for r in results if isinstance(r, dict)]
            return filtered, (OUTCOME_OK if filtered else OUTCOME_OK_EMPTY)
        return [], OUTCOME_OK_EMPTY

    def _fetch_endpoint(self, endpoint: str, query: str, limit: int) -> list[dict[str, Any]]:
        """Backward-compatible wrapper used by existing tests."""
        return self._fetch_endpoint_classified(endpoint, query, limit)[0]

    def fetch_classified(self, query: str, limit: int = 50) -> tuple[list[NewsItem], str]:
        if not self.api_key:
            return [], OUTCOME_AUTH_FAILED

        endpoints = [
            ("https://api.search.brave.com/res/v1/news/search", "news"),
            ("https://api.search.brave.com/res/v1/web/search", "web"),
        ]
        results: list[dict[str, Any]] = []
        last_outcome = OUTCOME_OK_EMPTY
        endpoint_name = "news"
        for endpoint, label in endpoints:
            try:
                raw, ep_outcome = self._fetch_endpoint_classified(endpoint, query, limit)
            except Exception:
                raw, ep_outcome = [], OUTCOME_ERROR
            last_outcome = ep_outcome
            if raw:
                results = raw
                endpoint_name = label
                break
            # Auth failures are deterministic — don't try the next endpoint
            if ep_outcome == OUTCOME_AUTH_FAILED:
                return [], OUTCOME_AUTH_FAILED

        if not results:
            return [], last_outcome

        items: list[NewsItem] = []
        for result in results[:limit]:
            profile = result.get("profile") or {}
            source_name = (
                result.get("source")
                or result.get("publisher")
                or (profile.get("name") if isinstance(profile, dict) else None)
                or self.name
            )
            published_at = (
                result.get("published")
                or result.get("date")
                or result.get("age")
                or result.get("page_age")
                or result.get("timestamp")
            )
            summary = result.get("description") or result.get("snippet") or ""
            content = summary or self._result_text(result)
            items.append(
                NewsItem(
                    datetime_utc=coerce_datetime(published_at),
                    pub_time_is_fetch_time=not has_usable_datetime(published_at),
                    source=source_name,
                    headline=result.get("title") or "",
                    url=result.get("url") or result.get("link") or "",
                    summary=summary,
                    content=content,
                    language=result.get("language") or result.get("lang") or "en",
                    metadata={"source_api": self.name, "endpoint": endpoint_name, "raw_source": source_name},
                    source_reliability=self.reliability,
                )
            )

        return items, (OUTCOME_OK if items else OUTCOME_OK_EMPTY)

    def fetch(self, query: str, limit: int = 50) -> list[NewsItem]:
        return self.fetch_classified(query, limit)[0]


class RssSource(BaseNewsSource):
    name = "rss"
    reliability = 0.7

    def __init__(self, feed_urls: list[str] | None = None, session: requests.Session | None = None):
        self.feed_urls = [feed.strip() for feed in (feed_urls or []) if feed.strip()]
        self.session = session or requests.Session()

    @staticmethod
    def _matches_query(text: str, query: str) -> bool:
        if not query:
            return True
        query_terms = [term.lower() for term in re.findall(r"[A-Za-z0-9$.-]+", query)]
        text_lower = text.lower()
        return any(term in text_lower for term in query_terms if term)

    # Base delay (seconds) applied before every Yahoo RSS request to avoid
    # aggressive rate-limiting. Yahoo Finance RSS enforces strict per-IP limits.
    _YAHOO_BASE_DELAY = 2.0

    def fetch_classified(self, query: str, limit: int = 50) -> tuple[list[NewsItem], str]:
        if not self.feed_urls:
            return [], OUTCOME_OK_EMPTY
        items: list[NewsItem] = []
        last_outcome = OUTCOME_OK_EMPTY
        for feed_url in self.feed_urls:
            # Apply a mandatory base delay before hitting Yahoo RSS endpoints
            if "yahoo.com" in feed_url.lower():
                time.sleep(self._YAHOO_BASE_DELAY)
            try:
                response, outcome = request_with_outcome(self.session, "get", feed_url, timeout=20)
                if response is None:
                    last_outcome = outcome
                    logger.warning("RSS fetch failed for %s (%s)", feed_url, outcome)
                    continue
            except Exception:
                last_outcome = OUTCOME_ERROR
                logger.warning("RSS fetch error for %s", feed_url)
                continue

            try:
                root = ET.fromstring(response.text)
            except ET.ParseError:
                last_outcome = OUTCOME_PARSE_ERROR
                logger.warning("RSS parse failed for %s", feed_url)
                continue

            channel = root.find("channel")
            channel_title = "rss"
            if channel is not None and channel.findtext("title"):
                channel_title = channel.findtext("title") or "rss"

            for entry in root.findall(".//item"):
                title = (entry.findtext("title") or "").strip()
                summary = (entry.findtext("description") or entry.findtext("summary") or "").strip()
                content = (entry.findtext("content:encoded") or "").strip()
                text = f"{title} {summary} {content}".strip()
                if not self._matches_query(text, query):
                    continue

                url = (entry.findtext("link") or "").strip()
                pub_date = entry.findtext("pubDate") or entry.findtext("updated") or entry.findtext("published")
                items.append(
                    NewsItem(
                        datetime_utc=coerce_datetime(pub_date),
                        source=channel_title,
                        headline=title,
                        url=url,
                        summary=summary,
                        content=content,
                        metadata={"source_api": self.name, "feed_url": feed_url},
                        source_reliability=self.reliability,
                    )
                )
                if len(items) >= limit:
                    return items, OUTCOME_OK

        if items:
            return items, OUTCOME_OK
        return [], last_outcome

    def fetch(self, query: str, limit: int = 50) -> list[NewsItem]:
        return self.fetch_classified(query, limit)[0]


def fuzzy_title_match(left: str, right: str) -> float:
    return SequenceMatcher(None, (left or "").lower(), (right or "").lower()).ratio()


class DuckDuckGoSource(BaseNewsSource):
    """DuckDuckGo HTML search adapter.

    Uses POST to https://html.duckduckgo.com/html/ with a browser User-Agent.
    GET requests to DDG are blocked with a CAPTCHA page; POST is not.
    """
    name = "duckduckgo"
    reliability = 0.65

    _USER_AGENT = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )

    def __init__(self, session: requests.Session | None = None):
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": self._USER_AGENT})

    def fetch_classified(self, query: str, limit: int = 25) -> tuple[list[NewsItem], str]:
        q = normalize_query(query)
        try:
            resp, outcome = request_with_outcome(
                self.session, "post",
                "https://html.duckduckgo.com/html/",
                data={"q": q},
                timeout=15,
            )
            if resp is None:
                return [], outcome
            html = resp.text
        except Exception:
            return [], OUTCOME_ERROR

        soup = BeautifulSoup(html, "html.parser")
        items: list[NewsItem] = []

        # Primary: <a class="result__a"> inside <div class="result">
        result_links = soup.select("a.result__a")
        if result_links:
            for a in result_links[:limit]:
                title = (a.get_text(separator=" ") or "").strip()
                href = a.get("href") or ""
                # snippet is a sibling element with class result__snippet
                parent = a.find_parent("div", class_="result")
                snippet = ""
                if parent:
                    snip_el = parent.find(class_="result__snippet")
                    if snip_el:
                        snippet = snip_el.get_text(separator=" ").strip()
                if not title or not href:
                    continue
                items.append(NewsItem(
                    datetime_utc=coerce_datetime(pd.Timestamp.utcnow()),
                    pub_time_is_fetch_time=True,
                    source="duckduckgo",
                    headline=title,
                    url=canonicalize_url(href),
                    summary=snippet,
                    content=snippet,
                    language="en",
                    metadata={"source_api": "duckduckgo"},
                    source_reliability=self.reliability,
                ))
        else:
            # Fallback: any div.result with an anchor
            for r in soup.find_all("div", class_=re.compile(r"\bresult\b"))[:limit]:
                a = r.find("a", href=True)
                if not a:
                    continue
                title = (a.get_text(separator=" ") or "").strip()
                href = a.get("href") or ""
                if not title or not href:
                    continue
                items.append(NewsItem(
                    datetime_utc=coerce_datetime(pd.Timestamp.utcnow()),
                    pub_time_is_fetch_time=True,
                    source="duckduckgo",
                    headline=title,
                    url=canonicalize_url(href),
                    summary="",
                    content="",
                    language="en",
                    metadata={"source_api": "duckduckgo"},
                    source_reliability=self.reliability,
                ))

        if not items:
            logger.warning("DuckDuckGo returned 0 results for '%s' (HTML structure may have changed)", query)
        return items, (OUTCOME_OK if items else OUTCOME_OK_EMPTY)

    def fetch(self, query: str, limit: int = 25) -> list[NewsItem]:
        return self.fetch_classified(query, limit)[0]


class OpenBBNewsSource(BaseNewsSource):
    """News source backed by OpenBB's obb.news.company() endpoint.

    Requires: pip install openbb openbb-yfinance
    No API key needed for the yfinance provider (default).
    Paid providers (Benzinga, Biztoc) can be unlocked by setting
    OPENBB_NEWS_PROVIDER in .env (e.g. "benzinga") and supplying
    the provider's API key via the OpenBB credentials system.

    # BACKUP NOTE: original news sources (Brave, DDG, GDELT, RSS) remain
    # active — this source is additive, not a replacement.
    """
    query_style = "ticker"
    name = "openbb_news"
    reliability = 0.85

    # Explicit map for common USDT exchange pairs to Yahoo Finance news symbols.
    # yfinance's news endpoint only recognises Yahoo Finance symbol format (e.g.
    # "BTC-USD"), not Binance/exchange-format pairs like "BTCUSDT".
    _CRYPTO_USDT_MAP: dict[str, str] = {
        "BTCUSDT":   "BTC-USD",
        "ETHUSDT":   "ETH-USD",
        "SOLUSDT":   "SOL-USD",
        "ADAUSDT":   "ADA-USD",
        "BNBUSDT":   "BNB-USD",
        "XRPUSDT":   "XRP-USD",
        "DOGEUSDT":  "DOGE-USD",
        "DOTUSDT":   "DOT-USD",
        "MATICUSDT": "MATIC-USD",
        "LTCUSDT":   "LTC-USD",
        "AVAXUSDT":  "AVAX-USD",
        "LINKUSDT":  "LINK-USD",
        "UNIUSDT":   "UNI-USD",
        "ATOMUSDT":  "ATOM-USD",
    }

    @classmethod
    def map_to_news_ticker(cls, ticker: str) -> str:
        """Map an exchange-format crypto pair to a yfinance news-compatible symbol.

        yfinance's news endpoint uses Yahoo Finance symbol format (e.g. "BTC-USD")
        rather than exchange pair format (e.g. "BTCUSDT", "ETHUSDC").  Equity
        tickers (e.g. "AAPL", "MSFT") are returned unchanged.

        Examples:
            "BTCUSDT"  -> "BTC-USD"
            "ETHUSDT"  -> "ETH-USD"
            "SOLUSDC"  -> "SOL-USD"
            "AAPL"     -> "AAPL"      (equity — unchanged)
        """
        upper = ticker.upper()
        # 1. Explicit lookup first (handles edge cases like MATICUSDT)
        if upper in cls._CRYPTO_USDT_MAP:
            return cls._CRYPTO_USDT_MAP[upper]
        # 2. Generic rule: *USDT  or *USDC  suffix → BASE-USD
        for suffix in ("USDT", "USDC"):
            if upper.endswith(suffix) and len(upper) > len(suffix):
                return upper[: -len(suffix)] + "-USD"
        # 3. Pass equity/non-crypto tickers through unchanged
        return upper

    def __init__(self, provider: str = "yfinance"):
        self.provider = provider

    def fetch_classified(self, query: str, limit: int = 25) -> tuple[list[NewsItem], str]:
        # query is typically "AAPL" or "Apple AAPL earnings"
        # Extract the ticker symbol (first word, strip non-alphanumeric)
        raw_ticker = query.split()[0].upper()
        # Map crypto exchange pairs (e.g. BTCUSDT) to yfinance news symbols (BTC-USD).
        ticker = self.map_to_news_ticker(raw_ticker)
        if ticker != raw_ticker:
            logger.debug("OpenBB news: mapped ticker %s -> %s for yfinance news provider", raw_ticker, ticker)
        try:
            from openbb import obb
            result = obb.news.company(ticker, limit=limit, provider=self.provider)
            raw = result.results if hasattr(result, "results") else []
        except Exception as e:
            # OpenBB hides the underlying HTTP status; classify best-effort from the
            # exception message. This is intentionally conservative — we only promote
            # to rate_limited/auth_failed when the exception text is unambiguous.
            msg = str(e).lower()
            if "401" in msg or "403" in msg or "unauthorized" in msg or "forbidden" in msg or "invalid" in msg and "key" in msg:
                logger.warning("OpenBB news: auth failure for %s", ticker)
                return [], OUTCOME_AUTH_FAILED
            if "429" in msg or "rate limit" in msg or "too many" in msg:
                logger.warning("OpenBB news: rate limited for %s", ticker)
                return [], OUTCOME_RATE_LIMITED
            if "timeout" in msg:
                logger.warning("OpenBB news: timeout for %s", ticker)
                return [], OUTCOME_TIMEOUT
            logger.warning("OpenBB news fetch failed for %s: %s", ticker, type(e).__name__)
            # yfinance's own news call broke (it reports "YAHOO! FINANCE IS CURRENTLY DOWN" even while Yahoo
            # answers) -- fall back to Yahoo's public search endpoint, which also carries real publish times.
            fallback = self._yahoo_search_news(ticker, limit)
            if fallback:
                return fallback, OUTCOME_OK
            return [], OUTCOME_ERROR

        items: list[NewsItem] = []
        for article in raw:
            try:
                # OpenBB normalises fields across providers
                pub_date = getattr(article, "date", None) or getattr(article, "published_utc", None)
                if pub_date and hasattr(pub_date, "replace"):
                    dt = pub_date if pub_date.tzinfo else pub_date.replace(tzinfo=timezone.utc)
                    fetch_clock = False
                else:
                    dt = datetime.now(timezone.utc)
                    fetch_clock = True       # no publication date given: this is just when we fetched it

                headline = str(getattr(article, "title", "") or "").strip()
                url = str(getattr(article, "url", "") or "").strip()
                summary = str(getattr(article, "text", "") or getattr(article, "summary", "") or "").strip()
                source = str(getattr(article, "source", self.provider) or self.provider)

                if not headline or not url:
                    continue

                items.append(NewsItem(
                    datetime_utc=dt,
                    source=f"openbb:{source}",
                    headline=headline,
                    url=url,
                    summary=summary[:500],
                    content="",
                    source_reliability=self.reliability,
                    pub_time_is_fetch_time=fetch_clock,
                ))
            except Exception as e:
                logger.debug("OpenBB news item parse error: %s", e)
                continue

        logger.info(
            "OpenBB news: %d articles for %s (provider=%s)%s",
            len(items),
            ticker,
            self.provider,
            f" [mapped from {raw_ticker}]" if ticker != raw_ticker else "",
        )
        if not items:
            # yfinance can also "succeed" with an empty list (reported for BTCUSDT, although it maps to BTC-USD),
            # so an empty answer gets the same backup as a failed one.
            items = self._yahoo_search_news(ticker, limit)
        return items, (OUTCOME_OK if items else OUTCOME_OK_EMPTY)

    _YAHOO_SEARCH_URL = "https://query2.finance.yahoo.com/v1/finance/search"
    # Yahoo's search matches crypto news by coin NAME, not by "BTC-USD" (which returns nothing).
    _COIN_NAMES: dict[str, str] = {
        "BTC": "Bitcoin", "ETH": "Ethereum", "SOL": "Solana", "BNB": "BNB", "XRP": "XRP", "ADA": "Cardano",
        "DOGE": "Dogecoin", "DOT": "Polkadot", "LTC": "Litecoin", "AVAX": "Avalanche", "LINK": "Chainlink",
        "UNI": "Uniswap", "ATOM": "Cosmos", "MATIC": "Polygon",
    }

    def _yahoo_search_news(self, ticker: str, limit: int) -> list[NewsItem]:
        """Yahoo's public search endpoint as a backup for yfinance's broken news call. [] on any problem.

        Only used for the default yfinance provider; set OPENBB_NEWS_YAHOO_FALLBACK=false to switch it off.
        Items carry the real ``providerPublishTime`` (epoch seconds), so they are valid for event timing.
        """
        if self.provider != "yfinance" or os.getenv("OPENBB_NEWS_YAHOO_FALLBACK", "true").lower() in ("0", "false", "no", "off"):
            return []
        coin = self._COIN_NAMES.get(ticker[:-4]) if ticker.endswith("-USD") else None
        if ticker.endswith("-USD") and not coin:
            return []                              # unknown coin: Yahoo search cannot find it by ticker
        try:
            resp = requests.get(
                self._YAHOO_SEARCH_URL,
                params={"q": coin or ticker, "newsCount": max(1, min(int(limit), 50)), "quotesCount": 0},
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=4,
            )
            if resp.status_code != 200:
                return []
            raw = resp.json().get("news") or []
        except Exception as e:
            logger.debug("Yahoo search news fallback failed for %s: %s", ticker, type(e).__name__)
            return []
        items: list[NewsItem] = []
        for row in raw:
            try:
                headline = str(row.get("title") or "").strip()
                url = str(row.get("link") or "").strip()
                ts = row.get("providerPublishTime")
                if not headline or not url or not isinstance(ts, (int, float)) or ts <= 0:
                    continue                      # no usable publish time -> not valid for event timing
                if coin and ticker not in (row.get("relatedTickers") or []) and coin.lower() not in headline.lower():
                    continue                      # a name search is loose: keep only items tied to this coin
                items.append(NewsItem(
                    datetime_utc=datetime.fromtimestamp(ts, tz=timezone.utc),
                    source=f"openbb:{row.get('publisher') or 'yahoo'}",
                    headline=headline,
                    url=url,
                    summary="",
                    content="",
                    source_reliability=self.reliability,
                    pub_time_is_fetch_time=False,
                ))
            except Exception:
                continue
        logger.info("OpenBB news: Yahoo search fallback returned %d articles for %s", len(items), ticker)
        return items

    def fetch(self, query: str, limit: int = 25) -> list[NewsItem]:
        return self.fetch_classified(query, limit)[0]


class McpDuckDuckGoSource(BaseNewsSource):
    """MCP DuckDuckGo source placeholder.

    Note: The actual MCP DuckDuckGo integration is performed by the MCP agent
    at runtime. This placeholder exists so the pipeline can include the
    source when configured, but it intentionally returns an empty list and
    logs an informational message explaining that the agent handles the
    integration.
    """
    name = "mcp_duckduckgo"
    reliability = 0.85

    def fetch(self, query: str, limit: int = 50) -> list[NewsItem]:
        logger.info(
            "MCP DuckDuckGo fetch requested for query=%s limit=%s: MCP integration is handled by the agent at runtime; returning placeholder empty list.",
            query,
            limit,
        )
        return []

    def fetch_classified(self, query: str, limit: int = 50) -> tuple[list[NewsItem], str]:
        self.fetch(query, limit)  # trigger the informational log
        return [], OUTCOME_OK_EMPTY
