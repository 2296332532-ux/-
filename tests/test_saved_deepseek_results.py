"""离线回放测试：不调用任何网络 API，用已保存的真实 DeepSeek 结果复核 JSON/CSV/原始返回。"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in [ROOT / "scripts", ROOT / "ml"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from exp3_llm_eval import check_result, cls_metrics  # noqa: E402
from exp3_deepseek_noise_analysis import template_semantic_label  # noqa: E402
import llm_client as LC  # noqa: E402

REPORTS = ROOT / "reports"
LABELS = ["abuse", "ad", "normal", "privacy"]


def _load_rows():
    with open(REPORTS / "task3_deepseek_predictions_200.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _load_summary():
    return json.loads((REPORTS / "task3_deepseek_summary.json").read_text(encoding="utf-8"))


def test_saved_deepseek_predictions_match_summary_metrics_and_checks():
    rows = _load_rows()
    summary = _load_summary()
    assert len(rows) == 200
    assert len({r["text_id"] for r in rows}) == 200
    assert summary["meta"]["backend"] == "deepseek"
    assert summary["meta"]["model_requested"] == "deepseek-chat"
    assert summary["meta"]["model_response"] == "deepseek-flash"
    assert summary["usage"]["api_calls"] == 202
    assert summary["non_degraded_count"] == 200 and summary["degraded_count"] == 0
    assert summary["source_counts"] == {"deepseek": 200}
    assert summary["attempts_counts"] == {"1": 198, "2": 2}
    assert summary["evidence_kind_counts"] == {"violation": 114, "normal_context": 82, "model_quote": 4}
    assert summary["usage"]["usage_totals"]["total_tokens"] == 16409
    assert summary["checks"]["all_ok"] == 200
    # 从 CSV 独立重算指标，必须等于保存的汇总
    metrics = cls_metrics([r["true_label"] for r in rows], [r["pred_label"] for r in rows], LABELS)
    assert metrics == summary["metrics_all_with_fallback"]
    assert metrics["accuracy"] == 0.9 and metrics["macro_f1"] == 0.8989
    # 每条结果的字段、标签、证据子串与字符偏移都可直接核对
    for r in rows:
        text = r["text"]
        result = {"label": r["pred_label"], "confidence": float(r["confidence"]),
                  "evidence": r["evidence"], "evidence_start": int(r["evidence_start"]),
                  "evidence_end": int(r["evidence_end"]), "evidence_kind": r["evidence_kind"],
                  "source": r["source"], "degraded": r["degraded"] == "True", "attempts": int(r["attempts"])}
        chk = check_result(text, result)
        assert chk["all_ok"], r["text_id"]
        assert r["all_checks_ok"] == "True"
        assert r["source"] == "deepseek" and r["degraded"] == "False"
        assert text[int(r["evidence_start"]):int(r["evidence_end"])] == r["evidence"] in text


def test_saved_raw_responses_count_matches_attempts_and_parse_as_json():
    rows = _load_rows()
    raw = [json.loads(line) for line in (REPORTS / "task3_deepseek_raw.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(raw) == 202 == sum(int(r["attempts"]) for r in rows)
    by_id = Counter(e["text_id"] for e in raw)
    assert by_id == {r["text_id"]: int(r["attempts"]) for r in rows}
    invalid = []
    for e in raw:
        try:
            obj = LC.LLMClient._parse_json_object(e["raw"])
        except LC.OutputValidationError:
            invalid.append(e["text_id"])
            continue
        assert isinstance(obj, dict)
        assert obj["label"] in LABELS and isinstance(obj["confidence"], (int, float))
        assert 0 <= float(obj["confidence"]) <= 1 and isinstance(obj["evidence"], str)
    # 仅有的两次无法解析的原始响应，正是随后触发重试的两条
    assert invalid == ["t0012", "t0020"]
    # 两条重试记录：第一轮 evidence 字符串含未转义换行导致 JSON 非法，第二轮修正
    retried = {r["text_id"] for r in rows if int(r["attempts"]) > 1}
    assert retried == {"t0012", "t0020"}
    for tid in retried:
        raws = [e["raw"] for e in raw if e["text_id"] == tid]
        assert len(raws) == 2
        # 第一轮原始文本里 evidence 字符串带未转义换行，导致 JSON 解析失败；第二轮是合法 JSON
        assert "\n" in raws[0]
        second = LC.LLMClient._parse_json_object(raws[1])
        assert second["label"] == "normal" and "\n" not in second["evidence"]
        assert second["evidence"] in next(r["text"] for r in rows if r["text_id"] == tid)


def test_saved_deepseek_label_noise_subgroup_analysis_is_reproducible():
    rows = _load_rows()
    sub = json.loads((REPORTS / "task3_deepseek_subgroups.json").read_text(encoding="utf-8"))
    assert len([r for r in rows if r["label_source"] == "groupA"]) == 184
    assert len([r for r in rows if r["label_source"] == "groupB"]) == 16
    for src in ["groupA", "groupB"]:
        subrows = [r for r in rows if r["label_source"] == src]
        m = cls_metrics([r["true_label"] for r in subrows], [r["pred_label"] for r in subrows], LABELS)
        saved = sub["by_label_source"][src]
        assert saved["n"] == len(subrows)
        assert m["accuracy"] == saved["accuracy"] and m["macro_f1"] == saved["macro_f1"]
        assert m["per_class"] == saved["per_class"]
    assert sub["by_label_source"]["groupA"]["accuracy"] == 0.9783
    assert sub["by_label_source"]["groupA"]["macro_f1"] == 0.9823
    assert sub["stored_label_vs_template_semantic_conflicts"] == 16
    assert sub["conflict_sources"] == {"groupB": 16}
    assert sub["groupB_model_matches_template_semantic"] == "16/16"
    sem = [template_semantic_label(r["text"]) for r in rows]
    assert all(s is not None for s in sem)
    sem_metrics = cls_metrics(sem, [r["pred_label"] for r in rows], LABELS)
    assert sem_metrics == sub["template_semantic_metrics"]
    assert sem_metrics["accuracy"] == 0.98 and sem_metrics["macro_f1"] == 0.9836
    # 仅靠模板语义规则即可独立找到 16 条冲突，且全部来自 groupB
    conflicts = [r for r, s in zip(rows, sem) if r["true_label"] != s]
    assert len(conflicts) == 16 and all(r["label_source"] == "groupB" for r in conflicts)


def test_no_api_key_material_in_saved_reports_or_raw_outputs():
    pattern = re.compile(r"sk-[A-Za-z0-9]{20,}")
    for name in ["task3_deepseek_predictions_200.csv", "task3_deepseek_raw.jsonl",
                 "task3_deepseek_summary.json", "task3_deepseek_report.md", "task3_deepseek_subgroups.json"]:
        text = (REPORTS / name).read_text(encoding="utf-8-sig")
        assert not pattern.search(text), name
