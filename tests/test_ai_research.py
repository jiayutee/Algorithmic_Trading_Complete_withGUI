from unittest.mock import MagicMock, patch

import pytest

from core.ai_research import research_event


@pytest.fixture(autouse=True)
def _isolated_guard_rails(monkeypatch, tmp_path):
    """Audit log into tmp, fresh call budget and caches for every test."""
    from core import ai_research
    monkeypatch.setenv("AI_RESEARCH_LOG_DIR", str(tmp_path / "audit"))
    monkeypatch.delenv("AI_RESEARCH_MAX_CALLS_PER_HOUR", raising=False)
    monkeypatch.delenv("AI_RESEARCH_AUDIT", raising=False)
    ai_research._call_times.clear()
    ai_research._note_cache.clear()
    ai_research._reading_cache.clear()


def _mock_groq_response(payload):
    import json
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {"choices": [{"message": {"content": json.dumps(payload)}}]}
    return resp


def test_returns_none_without_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    result = research_event(headline="Company beats earnings", summary="", symbol="AAPL",
                             event_category="earnings", sentiment_label="positive")
    assert result is None


def test_returns_none_when_disabled(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("AI_RESEARCH_ENABLED", "false")
    result = research_event(headline="Company beats earnings", summary="", symbol="AAPL",
                             event_category="earnings", sentiment_label="positive")
    assert result is None


def test_returns_none_for_empty_headline(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    result = research_event(headline="", summary="", symbol="AAPL",
                             event_category="unclassified", sentiment_label="unknown")
    assert result is None


def test_successful_call_returns_structured_note(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    payload = {
        "conditional_bias": "bullish",
        "confidence": 0.62,
        "reasoning": "The headline states a confirmed earnings beat for the named company.",
        "contrary_view": "The beat may already be priced in.",
        "corroboration_needed": ["Check guidance", "Check margins"],
    }
    with patch("core.ai_research.requests.post", return_value=_mock_groq_response(payload)) as mock_post:
        result = research_event(headline="Acme Corp beats earnings estimates", summary="Q3 results",
                                 symbol="ACME", event_category="earnings", sentiment_label="positive")
    assert mock_post.called
    assert result["conditional_bias"] == "bullish"
    assert result["confidence"] == 0.62
    assert "confirmed earnings beat" in result["reasoning"]
    assert result["corroboration_needed"] == ["Check guidance", "Check margins"]
    assert result["method"].startswith("ai-research-groq-")
    assert "not independently verified" in result["limitations"].lower()


def test_invalid_bias_falls_back_to_unclear(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    payload = {"conditional_bias": "definitely up", "confidence": 5, "reasoning": "Some reasoning text here."}
    with patch("core.ai_research.requests.post", return_value=_mock_groq_response(payload)):
        result = research_event(headline="Something happened", summary="", symbol="AAPL",
                                 event_category="unclassified", sentiment_label="unknown")
    assert result["conditional_bias"] == "unclear"
    assert result["confidence"] == 1.0  # clamped


def test_missing_reasoning_returns_none(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    payload = {"conditional_bias": "bullish", "confidence": 0.5}
    with patch("core.ai_research.requests.post", return_value=_mock_groq_response(payload)):
        result = research_event(headline="Something happened", summary="", symbol="AAPL",
                                 event_category="unclassified", sentiment_label="unknown")
    assert result is None


def test_network_failure_returns_none(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    with patch("core.ai_research.requests.post", side_effect=Exception("network error")):
        result = research_event(headline="Something happened", summary="", symbol="AAPL",
                                 event_category="unclassified", sentiment_label="unknown")
    assert result is None


def test_malformed_json_returns_none(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {"choices": [{"message": {"content": "not json"}}]}
    with patch("core.ai_research.requests.post", return_value=resp):
        result = research_event(headline="Something happened", summary="", symbol="AAPL",
                                 event_category="unclassified", sentiment_label="unknown")
    assert result is None


def test_token_limit_leaves_room_for_a_reasoning_models_hidden_thinking(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    payload = {"conditional_bias": "unclear", "confidence": 0.3, "reasoning": "Too vague to call a direction."}
    with patch("core.ai_research.requests.post", return_value=_mock_groq_response(payload)) as mock_post:
        research_event(headline="Something happened", summary="", symbol="AAPL", event_category="unclassified", sentiment_label="unknown")
    assert mock_post.call_args.kwargs["json"]["max_tokens"] >= 1000
    assert mock_post.call_args.kwargs["json"]["model"] == "openai/gpt-oss-120b"


# ------------------------------------------------------------------ batch model readings
import json as _json

from core import ai_research as ar


def _batch_response(rows):
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {"choices": [{"message": {"content": _json.dumps({"results": rows})}}]}
    return resp


def _items(n):
    return [{"id": f"e{i}", "headline": f"Headline number {i}", "summary": ""} for i in range(n)]


def test_read_events_needs_a_key_and_respects_the_off_switch(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert ar.read_events(_items(2), "BTCUSDT") == {}
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("AI_RESEARCH_ENABLED", "false")
    with patch("core.ai_research.requests.post") as post:
        assert ar.read_events(_items(2), "BTCUSDT") == {}
        post.assert_not_called()


def test_read_events_maps_rows_by_id_clamps_and_drops_bad_rows(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    ar._reading_cache.clear()
    rows = [{"id": 1, "bias": "bullish", "confidence": 0.9, "reason": "ETF inflows"},
            {"id": 2, "bias": "sideways", "confidence": 0.9, "reason": "invalid bias"},       # dropped
            {"id": 3, "bias": "bearish", "confidence": 7, "reason": "clamped"},
            {"id": 3, "bias": "bullish", "confidence": 0.5, "reason": "duplicate id ignored"},
            {"id": 99, "bias": "bullish", "confidence": 0.5, "reason": "out of range"},
            {"id": "x", "bias": "bullish", "confidence": 0.5, "reason": "bad id"}]
    with patch("core.ai_research.requests.post", return_value=_batch_response(rows)):
        out = ar.read_events(_items(3), "BTCUSDT")
    assert set(out) == {"e0", "e2"}
    assert out["e0"]["bias"] == "bullish" and out["e2"]["bias"] == "bearish" and out["e2"]["confidence"] == 1.0
    assert out["e0"]["method"].startswith("model-reading-groq-")


def test_read_events_chunks_caches_and_survives_a_failed_chunk(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    ar._reading_cache.clear()
    calls = []

    def fake_post(url, **kw):
        calls.append(kw["json"]["messages"][1]["content"])
        if len(calls) == 1:
            raise RuntimeError("network down")                       # first chunk fails
        return _batch_response([{"id": i, "bias": "bullish", "confidence": 0.8, "reason": "r"} for i in range(1, 11)])

    with patch("core.ai_research.requests.post", side_effect=fake_post):
        out = ar.read_events(_items(15), "BTCUSDT")                  # 2 chunks: 10 + 5
    assert len(calls) == 2 and set(out) == {f"e{i}" for i in range(10, 15)}      # chunk 1 lost, chunk 2 kept
    with patch("core.ai_research.requests.post") as post:
        again = ar.read_events(_items(15)[10:], "BTCUSDT")                    # served from the cache
        post.assert_not_called()
    assert set(again) == set(out)


def test_read_events_stops_on_a_rate_limit(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    ar._reading_cache.clear()
    limited = MagicMock(status_code=429)
    with patch("core.ai_research.requests.post", return_value=limited) as post:
        assert ar.read_events(_items(25), "BTCUSDT") == {}
    assert post.call_count == 1                                       # did not hammer the free tier


# ------------------------------------------------------------------ guard rails borrowed from Dexter (ideas only)
def _audit_lines(tmp_path):
    files = list((tmp_path / "audit").glob("*.jsonl"))
    return [_json.loads(line) for f in files for line in f.read_text().splitlines()]


def _note_payload(reasoning="The headline states an earnings beat.", contrary="May be priced in."):
    return {"conditional_bias": "bullish", "confidence": 0.9, "reasoning": reasoning,
            "contrary_view": contrary, "corroboration_needed": ["Check guidance"]}


def test_every_call_is_written_to_the_audit_log(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    with patch("core.ai_research.requests.post", return_value=_mock_groq_response(_note_payload())):
        research_event(headline="Acme beats earnings", summary="", symbol="ACME",
                       event_category="earnings", sentiment_label="positive")
    with patch("core.ai_research.requests.post", side_effect=RuntimeError("down")):
        research_event(headline="Other news", summary="", symbol="ACME",
                       event_category="earnings", sentiment_label="positive")
    lines = _audit_lines(tmp_path)
    assert [l["kind"] for l in lines] == ["research_event", "research_event"]
    assert "Acme beats earnings" in lines[0]["input"] and lines[0]["result"]["conditional_bias"] == "bullish"
    assert lines[1]["error"] == "down" and "result" not in lines[1]


def test_audit_can_be_switched_off(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("AI_RESEARCH_AUDIT", "0")
    with patch("core.ai_research.requests.post", return_value=_mock_groq_response(_note_payload())):
        research_event(headline="Acme beats earnings", summary="", symbol="ACME",
                       event_category="earnings", sentiment_label="positive")
    assert _audit_lines(tmp_path) == []


def test_repeated_identical_request_is_served_from_cache(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    kw = dict(headline="Acme beats earnings", summary="", symbol="ACME", event_category="earnings", sentiment_label="positive")
    with patch("core.ai_research.requests.post", return_value=_mock_groq_response(_note_payload())) as post:
        first, second = research_event(**kw), research_event(**kw)
    assert post.call_count == 1 and first == second


def test_hourly_call_budget_stops_further_calls(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("AI_RESEARCH_MAX_CALLS_PER_HOUR", "2")
    with patch("core.ai_research.requests.post", return_value=_mock_groq_response(_note_payload())) as post:
        results = [research_event(headline=f"News {i}", summary="", symbol="ACME",
                                  event_category="x", sentiment_label="y") for i in range(4)]
    assert post.call_count == 2 and results[2] is None and results[3] is None


def test_self_check_flags_invented_numbers_and_caps_confidence(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    payload = _note_payload(reasoning="Revenue rose 23% to $4.1B, a strong beat.")
    with patch("core.ai_research.requests.post", return_value=_mock_groq_response(payload)):
        note = research_event(headline="Acme beats earnings", summary="", symbol="ACME",
                              event_category="earnings", sentiment_label="positive")
    assert note["self_check"]["passed"] is False and "23" in note["self_check"]["issues"][0]
    assert note["confidence"] == ar.SELF_CHECK_CONFIDENCE_CAP


def test_self_check_passes_numbers_present_in_the_input():
    assert ar.self_check(["Up 8% after the 1,000 BTC buy"], "Fund buys 1000 BTC; shares up 8%") == []
    assert ar.self_check(["Up 9%"], "shares up 8%") != []


def test_batch_reading_with_invented_number_cannot_colour_the_chart(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    rows = [{"id": 1, "bias": "bullish", "confidence": 0.95, "reason": "ETF saw $500M inflows"},
            {"id": 2, "bias": "bearish", "confidence": 0.9, "reason": "hack of the exchange"}]
    items = [{"id": "a", "headline": "ETF inflows reported", "summary": ""},
             {"id": "b", "headline": "Exchange hacked", "summary": ""}]
    with patch("core.ai_research.requests.post", return_value=_batch_response(rows)):
        out = ar.read_events(items, "BTCUSDT")
    assert out["a"]["confidence"] < ar.READING_MIN_CONFIDENCE and not out["a"]["self_check"]["passed"]
    assert out["b"]["confidence"] == 0.9 and out["b"]["self_check"]["passed"]


def test_eval_file_is_well_formed():
    data = _json.loads(ar.EVAL_PATH.read_text())
    ids = [it["id"] for it in data["items"]]
    assert len(ids) == len(set(ids)) >= 10
    assert all(it["expected"] in ar._ALLOWED_BIAS for it in data["items"])
    assert {it["expected"] for it in data["items"]} >= {"unclear", "bullish", "bearish"}


def test_score_eval_counts_accuracy_and_false_directional_calls():
    items = [{"id": "a", "expected": "unclear"}, {"id": "b", "expected": "bearish"}, {"id": "c", "expected": "unclear"}]
    readings = {"a": {"bias": "bullish", "confidence": 0.8}, "b": {"bias": "bearish", "confidence": 0.7},
                "c": {"bias": "bullish", "confidence": 0.3}}
    res = ar.score_eval(items, readings)
    assert res["correct"] == 1 and res["false_directional"] == 1 and res["answered"] == 3


def test_run_eval_groups_by_symbol_and_scores(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    path = tmp_path / "eval.json"
    path.write_text(_json.dumps({"items": [
        {"id": "x1", "symbol": "BTCUSDT", "headline": "Bitcoin surges", "expected": "unclear"},
        {"id": "x2", "symbol": "ETHUSDT", "headline": "ETF approved", "expected": "bullish"}]}))
    answers = {"BTCUSDT": [{"id": 1, "bias": "unclear", "confidence": 0.4, "reason": "past move"}],
               "ETHUSDT": [{"id": 1, "bias": "bullish", "confidence": 0.8, "reason": "new demand"}]}

    def fake_post(url, **kw):
        sym = kw["json"]["messages"][1]["content"].split("\n")[0].split(": ")[1]
        return _batch_response(answers[sym])

    with patch("core.ai_research.requests.post", side_effect=fake_post) as post:
        res = ar.run_eval(path)
    assert post.call_count == 2 and res["accuracy"] == 1.0 and res["false_directional"] == 0
    assert any(l["kind"] == "eval" for l in _audit_lines(tmp_path))


def test_eval_cli_without_key_exits_cleanly(monkeypatch, capsys):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert ar._main(["eval"]) == 2
    assert "GROQ_API_KEY" in capsys.readouterr().out


def test_caches_are_capped_and_drop_expired_entries(monkeypatch):
    monkeypatch.setattr(ar, "CACHE_MAX_ENTRIES", 3)
    cache = {"old": (0.0, "expired")}
    for i in range(5):
        ar._cache_put(cache, f"k{i}", i, ttl_s=3600)
    assert "old" not in cache and list(cache) == ["k2", "k3", "k4"]


def test_call_budget_holds_under_concurrent_callers(monkeypatch):
    import threading
    monkeypatch.setenv("AI_RESEARCH_MAX_CALLS_PER_HOUR", "5")
    granted, barrier = [], threading.Barrier(20)

    def worker():
        barrier.wait()
        granted.append(ar._take_call_slot())

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(granted) == 5
