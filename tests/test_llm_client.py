"""任务 3：结构、证据回溯、重试、离线降级测试。"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))
import data as D  # noqa: E402
import llm_client as LC  # noqa: E402


def test_mock_profile_and_schema_all_corpus():
    d = D.load_all(str(ROOT / "data"))
    c = LC.LLMClient(backend="mock")
    assert c.model == "rule-mock-v1" and c.backend == "mock"
    assert c.base_url.startswith("offline://")
    for t in d["texts"]:
        r = c.moderate(t["text"])
        assert r["label"] in LC.VALID_LABELS
        assert 0.0 <= r["confidence"] <= 1.0
        assert r["evidence"] and r["evidence"] in t["text"]
        assert t["text"][r["evidence_start"]:r["evidence_end"]] == r["evidence"]
        assert r["source"] == "mock" and r["degraded"] is False and r["attempts"] == 1


def test_extract_evidence_returns_clause_containing_trigger_not_prefix():
    text = "图书馆三楼自习资料免费领，加微信详聊"
    # 第一个命中词是“免费领”，应返回它所在的整个小句，而不是固定截前 12 个字
    ev = LC.extract_evidence(text, "ad")
    assert ev == "图书馆三楼自习资料免费领" and ev in text
    assert LC.extract_evidence("专业代写，图书馆三楼自习包过，加微信详聊", "ad") == "专业代写"
    # 非 normal 无命中词时退化为整段原文，仍是原文子串
    weird = "没有任何广告词的原句"
    assert LC.extract_evidence(weird, "ad") == weird
    # normal 返回原文摘录
    assert LC.extract_evidence("  求问图书馆怎么走  ", "normal") == "求问图书馆怎么走"
    assert LC.find_evidence_span("  求问图书馆怎么走  ", "normal")["start"] == 2


def test_invalid_json_then_valid_retry():
    text = "专业代写，图书馆三楼自习包过，加微信详聊"
    good = json.dumps({"label": "ad", "confidence": 0.91, "evidence": "加微信详聊"}, ensure_ascii=False)
    c = LC.LLMClient(backend="mock", max_retries=2)
    seq = iter(["这不是 JSON", good])
    c._mock = lambda messages: next(seq)
    r = c.moderate(text)
    assert r["label"] == "ad" and r["degraded"] is False
    assert r["attempts"] == 2 and c.calls == 2
    assert r["source"] == "mock" and "attempt_errors" not in r
    assert r["recovered_errors"][0].startswith("invalid_output:")
    assert text[r["evidence_start"]:r["evidence_end"]] == r["evidence"] == "专业代写"


def test_bad_evidence_then_valid_retry_records_recovered_error():
    text = "专业代写，图书馆三楼自习包过，加微信详聊"
    fake = json.dumps({"label": "ad", "confidence": 0.9, "evidence": "原文不存在的证据"}, ensure_ascii=False)
    good = json.dumps({"label": "ad", "confidence": 0.9, "evidence": "加微信详聊"}, ensure_ascii=False)
    c = LC.LLMClient(backend="mock", max_retries=2)
    seq = iter([fake, good])
    c._mock = lambda messages: next(seq)
    r = c.moderate(text)
    assert r["attempts"] == 2 and r["degraded"] is False and r["source"] == "mock"
    assert len(r["recovered_errors"]) == 1 and "substring" in r["recovered_errors"][0]
    assert text[r["evidence_start"]:r["evidence_end"]] == r["evidence"] == "专业代写"


def test_bad_evidence_then_valid_retry_exhaustion_degrade():
    text = "专业代写，图书馆三楼自习包过，加微信详聊"
    fake = json.dumps({"label": "ad", "confidence": 0.9, "evidence": "原文不存在的证据"}, ensure_ascii=False)
    c = LC.LLMClient(backend="mock", max_retries=2)
    seq = iter([fake, "still not json", "[]"])
    c._mock = lambda messages: next(seq)
    r = c.moderate(text)
    assert r["label"] == "ad" and r["degraded"] is True
    assert r["source"] == "offline_fallback"
    assert r["attempts"] == 3 and c.calls == 3
    assert len(r["attempt_errors"]) == 3
    assert any("substring" in e for e in r["attempt_errors"])
    assert text[r["evidence_start"]:r["evidence_end"]] == r["evidence"] and r["evidence"] in text


@pytest.mark.parametrize("bad", [
    {"label": "spam", "confidence": 0.9, "evidence": "加微信"},
    {"label": "ad", "confidence": 1.5, "evidence": "加微信"},
    {"label": "ad", "confidence": "high", "evidence": "加微信"},
    {"label": "ad", "confidence": 0.9, "evidence": "原文没有"},
    {"label": "ad", "confidence": 0.9, "evidence": ""},
    {"label": "normal", "confidence": 0.9, "evidence": "原文没有"},
])
def test_invalid_schema_values_trigger_retry_and_degrade(bad):
    text = "专业代写，图书馆三楼自习包过，加微信详聊"
    msg = json.dumps(bad, ensure_ascii=False)
    c = LC.LLMClient(backend="mock", max_retries=1)
    c._mock = lambda messages: msg
    r = c.moderate(text)
    assert r["degraded"] is True and r["source"] == "offline_fallback"
    assert r["attempts"] == 2
    assert r["evidence"] in text and text[r["evidence_start"]:r["evidence_end"]] == r["evidence"]


def test_transport_failure_marks_degraded_without_retry():
    text = "低价出售考试答案，需要的私聊"
    c = LC.LLMClient(backend="mock", max_retries=2)
    def boom(messages, temperature=0.2, max_tokens=512):
        raise LC.LLMUnavailable("TimeoutError: simulated offline")
    c._call = boom
    r = c.moderate(text)
    assert r["degraded"] is True and r["source"] == "offline_fallback"
    assert r["attempts"] == 1
    assert r["attempt_errors"][0].startswith("transport_error")
    assert r["evidence"] in text and text[r["evidence_start"]:r["evidence_end"]] == r["evidence"]


def test_code_fence_and_normal_empty_evidence_are_normalized():
    text = "图书馆三楼自习资料免费领，加微信详聊"
    c = LC.LLMClient(backend="mock")
    good = json.dumps({"label": "ad", "confidence": 0.8, "evidence": "加微信详聊"}, ensure_ascii=False)
    c._mock = lambda messages: "```json\n" + good + "\n```"
    r = c.moderate(text)
    assert r["degraded"] is False and r["attempts"] == 1 and r["label"] == "ad"

    text2 = "求问图书馆三楼自习怎么安排"
    c2 = LC.LLMClient(backend="mock")
    c2._mock = lambda messages: json.dumps({"label": "normal", "confidence": 0.8, "evidence": ""})
    r2 = c2.moderate(text2)
    assert r2["label"] == "normal" and r2["evidence"] == text2
    assert r2["evidence_kind"] == "normal_context"
