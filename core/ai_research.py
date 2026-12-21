"""Optional AI-generated research note for a single news event.

Best-effort only: this augments the deterministic reading in
`core.news_interpretation` with a free hosted LLM (Groq). It never blocks or
replaces the deterministic path -- any missing key, network error, timeout,
or malformed response returns ``None`` and the caller falls back to the
rule-based interpretation alone.

The model is told to reason ONLY from the supplied headline/summary text and
the existing sentiment-pipeline label (see core/sentiment.py), and to say
"unclear" rather than invent facts not present in that text. Output is a
hypothesis for the reader to check, never a forecast, trading signal, or
verified causal claim -- consistent with core/news_interpretation.py's
`conditional_bias_basis` / `limitations` fields.

Guard rails (ideas borrowed from virattt/dexter, MIT; no code copied):
- Audit trail: every model call is appended as one JSON line to
  ``logs/ai_research/YYYY-MM-DD.jsonl`` (override ``AI_RESEARCH_LOG_DIR``,
  off with ``AI_RESEARCH_AUDIT=0``): input, raw answer, parsed result, error,
  latency. Lets anyone check what a note was based on.
- Call budget: at most ``AI_RESEARCH_MAX_CALLS_PER_HOUR`` (default 60) model
  calls per process; a repeated identical request inside an hour is served from
  a cache instead of calling again (no runaway loops on the free tier).
- Self-check: a deterministic check (no extra model call) flags numbers in the
  model's answer that do not appear in the supplied text. A flagged answer has
  its confidence capped at ``SELF_CHECK_CONFIDENCE_CAP`` so it can never colour
  a chart event (see ``READING_MIN_CONFIDENCE``).
- Eval set: ``python -m core.ai_research eval`` scores the batch reader on
  ``training_ground/ai_research_eval.json`` (headlines with agreed answers).
"""
from __future__ import annotations

import collections
import datetime as _dt
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import requests

from core.logger import logger

_REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_CALLS_PER_HOUR_DEFAULT = 60
SELF_CHECK_CONFIDENCE_CAP = 0.5
_REQUEST_TTL_S = 3600
CACHE_MAX_ENTRIES = 500            # per cache; oldest entries are dropped beyond this so a long-running Dash process stays small
_call_times: collections.deque = collections.deque()
_call_lock = threading.Lock()      # Dash serves callbacks on threads: check-and-reserve must be one step
_note_cache: dict = {}


def _cache_put(cache: dict, key, value, ttl_s: float) -> None:
    """Store (now, value) under key, dropping expired entries and then the oldest beyond CACHE_MAX_ENTRIES."""
    now = time.time()
    for k in [k for k, (ts, _) in cache.items() if now - ts >= ttl_s]:
        cache.pop(k, None)
    cache.pop(key, None)
    cache[key] = (now, value)
    while len(cache) > CACHE_MAX_ENTRIES:
        cache.pop(next(iter(cache)))
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")


def _audit(record: dict) -> None:
    """Append one JSON line describing a model call. Never raises."""
    if os.getenv("AI_RESEARCH_AUDIT", "").strip().lower() in ("0", "false", "no"):
        return
    try:
        folder = Path(os.getenv("AI_RESEARCH_LOG_DIR") or _REPO_ROOT / "logs" / "ai_research")
        folder.mkdir(parents=True, exist_ok=True)
        now = _dt.datetime.now(_dt.timezone.utc)
        line = json.dumps({"ts": now.isoformat(timespec="seconds"), **record}, default=str, ensure_ascii=False)
        with open(folder / f"{now:%Y-%m-%d}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception as exc:  # noqa: BLE001 -- auditing must never break the caller
        logger.warning("AI research audit write failed: %s", exc)


def _take_call_slot() -> bool:
    """Reserve one model call within the hourly budget; False when the budget is spent."""
    try:
        limit = int(os.getenv("AI_RESEARCH_MAX_CALLS_PER_HOUR", MAX_CALLS_PER_HOUR_DEFAULT))
    except ValueError:
        limit = MAX_CALLS_PER_HOUR_DEFAULT
    with _call_lock:
        now = time.monotonic()
        while _call_times and now - _call_times[0] > 3600:
            _call_times.popleft()
        if len(_call_times) >= limit:
            spent = True
        else:
            _call_times.append(now)
            spent = False
    if spent:
        logger.warning("AI research call budget (%d/hour) spent; skipping the model call", limit)
    return not spent


def _numbers(text: str) -> set:
    return {n.replace(",", "") for n in _NUMBER_RE.findall(text or "")}


def self_check(answer_texts: list, source_text: str) -> list:
    """Deterministic check of a model answer against its input. Returns a list of issues (empty = passed).

    Flags numbers (prices, percentages, amounts, dates) that the answer states but the supplied text does not,
    the most common way a summarising model invents facts."""
    invented = sorted(_numbers(" ".join(t or "" for t in answer_texts)) - _numbers(source_text))
    return [f"number(s) not in the supplied text: {', '.join(invented[:5])}"] if invented else []

_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
_TIMEOUT_S = 12
# gpt-oss models spend part of this budget on hidden reasoning; at 400 tokens 5 of 8 live calls failed with
# HTTP 400 'max completion tokens reached before generating a valid document', at 1500 all 6 succeeded.
_MAX_TOKENS = 1500
_ALLOWED_BIAS = {"bullish", "bearish", "mixed", "unclear"}

_SYSTEM_PROMPT = (
    "You are a cautious financial-news research assistant. You are given one "
    "headline/summary, the asset it is being read against, an existing "
    "deterministic event category, and an existing sentiment-pipeline label "
    "(which may be wrong -- treat it as one input, not ground truth). "
    "Reason ONLY from the supplied text. Do not assume facts, dates, prices, "
    "or outcomes that are not stated. If the text is too vague, macro, or "
    "indirect to support a directional read for the named asset, say so -- "
    "do not force a bullish/bearish call. Respond with ONLY a JSON object: "
    '{"conditional_bias": "bullish|bearish|mixed|unclear", '
    '"confidence": 0.0-1.0, "reasoning": "2-3 sentences, cites only the '
    'supplied text", "contrary_view": "1-2 sentences on how this could be '
    'wrong", "corroboration_needed": ["short items to verify before acting"]}'
)


def _enabled() -> bool:
    if os.getenv("AI_RESEARCH_ENABLED", "").strip().lower() in ("0", "false", "no"):
        return False
    return bool(os.getenv("GROQ_API_KEY"))


def research_event(
    *,
    headline: str,
    summary: str,
    symbol: str,
    event_category: str,
    sentiment_label: str,
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any] | None:
    """Return a best-effort AI research note, or None if unavailable/unusable.

    Never raises: any failure (missing key, network, timeout, malformed
    response) is logged and swallowed so the caller can fall back to the
    deterministic interpretation alone.
    """
    api_key = api_key or os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    if os.getenv("AI_RESEARCH_ENABLED", "").strip().lower() in ("0", "false", "no"):
        return None

    model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")  # llama-3.3-70b-versatile retired by Groq (HTTP 404, 2026-09-23)
    headline = (headline or "").strip()
    summary = (summary or "").strip()
    if not headline:
        return None

    user_content = (
        f"Asset: {symbol}\n"
        f"Deterministic event category (rule-based, may be 'unclassified'): {event_category}\n"
        f"Sentiment-pipeline label (existing model, treat as one signal): {sentiment_label}\n"
        f"Headline: {headline}\n"
        f"Summary: {summary[:800] if summary else '(none supplied)'}"
    )

    cache_key = (model, user_content)
    cached = _note_cache.get(cache_key)
    if cached and time.time() - cached[0] < _REQUEST_TTL_S:
        return cached[1]
    if not _take_call_slot():
        return None

    started, content, row = time.monotonic(), None, None
    audit = {"kind": "research_event", "model": model, "symbol": symbol, "input": user_content}
    try:
        resp = requests.post(
            _GROQ_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.0,
                "max_tokens": _MAX_TOKENS,
            },
            timeout=_TIMEOUT_S,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        row = json.loads(content)
    except Exception as exc:  # pragma: no cover - network/API failures
        logger.warning("Groq AI research call failed, skipping: %s", exc)
        _audit({**audit, "raw": content, "error": str(exc), "latency_s": round(time.monotonic() - started, 2)})
        return None

    note = _build_note(row, model, user_content)
    _audit({**audit, "raw": content, "result": note, "latency_s": round(time.monotonic() - started, 2)})
    if note is not None:
        _cache_put(_note_cache, cache_key, note, _REQUEST_TTL_S)
    return note


def _build_note(row: Any, model: str, source_text: str) -> dict[str, Any] | None:
    if not isinstance(row, dict):
        return None

    bias = str(row.get("conditional_bias", "unclear")).strip().lower()
    if bias not in _ALLOWED_BIAS:
        bias = "unclear"
    try:
        confidence = float(row.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    reasoning = str(row.get("reasoning") or "").strip()
    if not reasoning:
        return None
    contrary_view = str(row.get("contrary_view") or "").strip()
    corroboration = row.get("corroboration_needed")
    if not isinstance(corroboration, list):
        corroboration = []
    corroboration = [str(item).strip() for item in corroboration if str(item).strip()][:5]
    issues = self_check([reasoning, contrary_view], source_text)
    if issues:
        confidence = min(confidence, SELF_CHECK_CONFIDENCE_CAP)

    return {
        "method": f"ai-research-groq-{model}",
        "conditional_bias": bias,
        "confidence": confidence,
        "reasoning": reasoning,
        "contrary_view": contrary_view or "Not supplied by the model.",
        "corroboration_needed": corroboration,
        "limitations": (
            "Hosted LLM hypothesis generated from the supplied headline/summary text only. "
            "Not independently verified, not a forecast, not a trading signal. "
            "May hallucinate despite instructions; corroborate before acting."
        ),
        "self_check": {"passed": not issues, "issues": issues},
    }


# --------------------------------------------------------------------- batch readings for the chart
# One short label per headline so Market Context can colour events the rule-based reading leaves "unknown". A labelling
# aid, not a forecast: nothing here has been shown to predict price (Phase 13.1 found the rule labels untestable; these
# have not been tested at all).
import hashlib

READING_CHUNK = 10                 # headlines per request: keeps each answer short and the free-tier token use low
READING_MAX_TOKENS = 4000          # reasoning models spend part of this on hidden thinking (see _MAX_TOKENS)
READING_TTL_S = 6 * 3600           # the same headline is not re-read on every refresh
READING_MIN_CONFIDENCE = 0.6       # a model reading colours an event only at or above this; fixed in advance, not tuned
_reading_cache: dict = {}

_READING_PROMPT = (
    "You label news headlines for a market-context chart of ONE asset. For each numbered headline decide what the "
    "reported event implies for that asset's price over the next few days IF the report is true, using only the text "
    "shown. Answer bullish, bearish, mixed or unclear. Rules: (1) A headline that only reports that price already moved "
    "(surges, drops, rallies, slides) describes the past, not a reason: answer unclear unless it also states a new cause "
    "with a clear implication. (2) Macro news or news about another asset is unclear unless the text links it to this "
    "asset. (3) Do not assume facts that are not in the text. (4) unclear is the right answer whenever the direction is "
    "not established. Respond with ONLY a JSON object: "
    '{"results": [{"id": 1, "bias": "bullish|bearish|mixed|unclear", "confidence": 0.0-1.0, "reason": "max 20 words"}]} '
    "with exactly one entry per headline; id must equal the headline's number."
)


def readings_enabled() -> bool:
    return _enabled()


def _reading_key(symbol: str, headline: str) -> tuple:
    return (symbol, hashlib.sha1(" ".join((headline or "").lower().split()).encode()).hexdigest())


def _parse_reading(row: dict, model: str, source_text: str = "") -> dict | None:
    bias = str(row.get("bias", "")).strip().lower()
    reason = str(row.get("reason") or "").strip()
    if bias not in _ALLOWED_BIAS or not reason:
        return None
    try:
        confidence = float(row.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    issues = self_check([reason], source_text) if source_text else []
    if issues:
        confidence = min(confidence, SELF_CHECK_CONFIDENCE_CAP)
    return {"bias": bias, "confidence": confidence, "reason": reason[:240],
            "method": f"model-reading-groq-{model}", "self_check": {"passed": not issues, "issues": issues}}


def read_events(items: list, symbol: str, *, api_key: str | None = None, model: str | None = None,
                deadline_s: float = 30.0) -> dict:
    """Model readings for ``items`` ([{'id','headline','summary','category'}]) -> {id: reading}; never raises.

    Missing key / disabled flag / failures give fewer (or no) entries; the caller keeps the rule-based reading for those.
    A rate limit (HTTP 429) stops further requests for this call instead of hammering the free tier."""
    api_key = api_key or os.getenv("GROQ_API_KEY")
    if not api_key or os.getenv("AI_RESEARCH_ENABLED", "").strip().lower() in ("0", "false", "no"):
        return {}
    model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    now, started = time.time(), time.monotonic()
    out, todo = {}, []
    for it in items:
        cached = _reading_cache.get((model,) + _reading_key(symbol, it["headline"]))
        if cached and now - cached[0] < READING_TTL_S:
            out[it["id"]] = cached[1]
        elif (it.get("headline") or "").strip():
            todo.append(it)
    for start in range(0, len(todo), READING_CHUNK):
        if time.monotonic() - started > deadline_s:
            break
        chunk = todo[start:start + READING_CHUNK]
        lines = "\n".join(
            f"{i + 1}. {it['headline'].strip()}" + (f" -- {it['summary'].strip()[:200]}" if (it.get("summary") or "").strip() else "")
            for i, it in enumerate(chunk))
        if not _take_call_slot():
            break
        user_content = f"Asset: {symbol}\n\nHeadlines:\n{lines}"
        audit, t0, rows = {"kind": "read_events", "model": model, "symbol": symbol, "input": user_content}, time.monotonic(), None
        try:
            resp = requests.post(
                _GROQ_URL, headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model, "temperature": 0.0, "max_tokens": READING_MAX_TOKENS,
                      "response_format": {"type": "json_object"},
                      "messages": [{"role": "system", "content": _READING_PROMPT},
                                   {"role": "user", "content": user_content}]},
                timeout=max(5.0, min(25.0, deadline_s - (time.monotonic() - started))))
            if resp.status_code == 429:
                logger.warning("Groq rate limit hit during model readings; skipping the rest")
                _audit({**audit, "error": "HTTP 429", "latency_s": round(time.monotonic() - t0, 2)})
                break
            resp.raise_for_status()
            rows = json.loads(resp.json()["choices"][0]["message"]["content"])["results"]
        except Exception as exc:  # noqa: BLE001 -- one bad chunk must not lose the rest
            logger.warning("Groq model-reading call failed, skipping this chunk: %s", exc)
            _audit({**audit, "error": str(exc), "latency_s": round(time.monotonic() - t0, 2)})
            continue
        _audit({**audit, "result": rows, "latency_s": round(time.monotonic() - t0, 2)})
        if not isinstance(rows, list):
            continue
        seen = set()
        for row in rows:
            try:
                idx = int(row["id"])
            except (KeyError, TypeError, ValueError):
                continue
            if not 1 <= idx <= len(chunk) or idx in seen or not isinstance(row, dict):
                continue
            seen.add(idx)
            item = chunk[idx - 1]
            reading = _parse_reading(row, model, f"{item['headline']} {item.get('summary') or ''}")
            if reading:
                out[item["id"]] = reading
                _cache_put(_reading_cache, (model,) + _reading_key(symbol, item["headline"]), reading, READING_TTL_S)
    return out


# --------------------------------------------------------------------- eval set
EVAL_PATH = _REPO_ROOT / "training_ground" / "ai_research_eval.json"


def score_eval(items: list, readings: dict) -> dict:
    """Score readings ({id: reading}) against the eval items' expected answers. Pure function, no network.

    ``false_directional`` counts items whose agreed answer is 'unclear' but the model made a bullish/bearish call
    at or above READING_MIN_CONFIDENCE -- the error that would wrongly colour a chart event."""
    rows, correct, false_dir, answered = [], 0, 0, 0
    for it in items:
        r = readings.get(it["id"])
        got = r["bias"] if r else None
        coloured = bool(r) and r["bias"] in ("bullish", "bearish") and r["confidence"] >= READING_MIN_CONFIDENCE
        answered += got is not None
        correct += got == it["expected"]
        false_dir += it["expected"] == "unclear" and coloured
        rows.append({"id": it["id"], "expected": it["expected"], "got": got,
                     "confidence": r["confidence"] if r else None, "ok": got == it["expected"]})
    n = len(items)
    return {"n": n, "answered": answered, "correct": correct, "accuracy": round(correct / n, 3) if n else None,
            "false_directional": false_dir, "rows": rows}


def run_eval(path: Path = EVAL_PATH, **kwargs) -> dict:
    """Run read_events over the eval file (one request per symbol group, free tier) and score it."""
    items = json.loads(Path(path).read_text())["items"]
    readings: dict = {}
    for sym in sorted({it["symbol"] for it in items}):
        group = [{"id": it["id"], "headline": it["headline"], "summary": ""} for it in items if it["symbol"] == sym]
        readings.update(read_events(group, sym, **kwargs))
    result = score_eval(items, readings)
    _audit({"kind": "eval", "model": kwargs.get("model") or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            "result": {k: v for k, v in result.items() if k != "rows"}})
    return result


def _main(argv: list | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="python -m core.ai_research")
    parser.add_argument("command", choices=["eval"])
    parser.add_argument("--file", default=str(EVAL_PATH))
    args = parser.parse_args(argv)
    if not readings_enabled():
        print("GROQ_API_KEY not set or AI_RESEARCH_ENABLED=false: nothing to evaluate (free-tier key: console.groq.com/keys)")
        return 2
    res = run_eval(Path(args.file))
    for row in res["rows"]:
        print(f"{row['id']}  expected={row['expected']:<8} got={str(row['got']):<8} {'ok' if row['ok'] else 'MISS'}")
    print(f"accuracy {res['correct']}/{res['n']} ({res['accuracy']}), answered {res['answered']}, "
          f"false directional calls {res['false_directional']}. Small fixed set: a sanity check, not a performance claim.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
