"""必做 3：大模型审核模块结构化输出、证据回溯、重试与离线降级验证。

运行:
    python scripts/exp3_llm_eval.py

输出（均在 reports/ 下）:
    task3_predictions_200.csv 与基线同口径的前 200 条逐条审核结果（含原文偏移）
    task3_robustness.json     故障注入场景（坏 JSON、假证据、始终失败、后端不可用等）的结果
    task3_summary.json        指标、字段完整性、证据回溯率、来源/降级计数
    task3_report.md           自动生成的小结

说明:
    * 默认 mock 后端离线运行；只报告实际测得的 mock 结果，不冒充真实大模型。
    * 基线的 200 条 Accuracy 0.825 / Macro-F1 0.8091 / 证据可回溯 96/200
      来自随附基线报告；本脚本用相同的前 200 条、相同标签规则做同口径对比。
"""
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))
import data as D  # noqa: E402
import llm_client as LC  # noqa: E402

REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)


def cls_metrics(y_true, y_pred, labels):
    import numpy as np
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    per = {}
    for c in labels:
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = {"precision": round(float(prec), 4), "recall": round(float(rec), 4),
                  "f1": round(float(f1), 4), "support": int((y_true == c).sum())}
    return {"accuracy": round(float((y_true == y_pred).mean()), 4),
            "macro_f1": round(float(np.mean([v["f1"] for v in per.values()])), 4),
            "per_class": per}


def check_result(text, r):
    required = {"label", "confidence", "evidence", "evidence_start", "evidence_end",
                "evidence_kind", "source", "degraded", "attempts"}
    checks = {
        "schema_keys_present": required.issubset(r.keys()),
        "label_valid": r.get("label") in LC.VALID_LABELS,
        "confidence_valid": isinstance(r.get("confidence"), (int, float)) and 0 <= r["confidence"] <= 1,
        "evidence_nonempty": isinstance(r.get("evidence"), str) and len(r["evidence"]) > 0,
        "evidence_is_substring": isinstance(r.get("evidence"), str) and r["evidence"] in text,
        "offset_exact": (isinstance(r.get("evidence"), str) and
                         text[r.get("evidence_start", -1):r.get("evidence_end", -1)] == r["evidence"]),
        "degraded_is_bool": isinstance(r.get("degraded"), bool),
        "attempts_positive": isinstance(r.get("attempts"), int) and r["attempts"] >= 1,
    }
    checks["all_ok"] = all(checks.values())
    return checks


def run_scenario(name, responses=None, call_exc=None, text="加微信免费领资料，图书馆三楼自习的"):
    client = LC.LLMClient(backend="mock", max_retries=2)
    calls = {"mock": 0}
    if responses is not None:
        seq = list(responses)
        def fake_mock(messages):
            calls["mock"] += 1
            v = seq[min(calls["mock"] - 1, len(seq) - 1)]
            if isinstance(v, Exception):
                raise v
            return v
        client._mock = fake_mock
    if call_exc is not None:
        def fake_call(messages, temperature=0.2, max_tokens=512):
            raise call_exc
        client._call = fake_call
    t0 = time.perf_counter()
    try:
        res = client.moderate(text)
        error = None
    except Exception as exc:  # 场景不应抛异常，记录失败
        res, error = None, f"{type(exc).__name__}: {exc}"
    elapsed = round((time.perf_counter() - t0) * 1000, 3)
    checks = check_result(text, res) if res is not None else None
    return {"scenario": name, "text": text, "result": res,
            "schema_and_evidence_checks": checks, "error": error,
            "client_calls": client.calls, "elapsed_ms": elapsed}


def main():
    t0 = time.time()
    d = D.load_all(str(ROOT / "data"))
    texts = d["texts"]
    client = LC.LLMClient(backend="mock")
    labels = sorted({t["label"] for t in texts})

    # ---- 1) all 900 for structural validity ----
    all_results, all_checks = [], []
    for t in texts:
        r = client.moderate(t["text"])
        all_results.append((t, r))
        all_checks.append(check_result(t["text"], r))
    # ---- 2) first 200 same as ml/train.py::run_llm ----
    pred_rows, pred_200 = [], []
    for t, r in all_results[:200]:
        pred_200.append(r)
        chk = check_result(t["text"], r)
        pred_rows.append({
            "text_id": t["text_id"], "true_label": t["label"], "label_source": t.get("label_source", ""),
            "pred_label": r["label"], "confidence": r["confidence"], "evidence": r["evidence"],
            "evidence_start": r["evidence_start"], "evidence_end": r["evidence_end"],
            "evidence_kind": r["evidence_kind"], "source": r["source"],
            "degraded": r["degraded"], "attempts": r["attempts"],
            "evidence_is_substring": chk["evidence_is_substring"], "offset_exact": chk["offset_exact"],
            "all_checks_ok": chk["all_ok"], "text": t["text"],
        })
    with open(REPORTS / "task3_predictions_200.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
        w.writeheader(); w.writerows(pred_rows)

    y200 = [t["label"] for t in texts[:200]]
    p200 = [r["label"] for r in pred_200]
    metrics200 = cls_metrics(y200, p200, labels)
    yall = [t["label"] for t in texts]; pall = [r["label"] for _, r in all_results]
    metrics_all = cls_metrics(yall, pall, labels)

    def counts(rows, checks):
        keys = ["schema_keys_present", "label_valid", "confidence_valid", "evidence_nonempty",
                "evidence_is_substring", "offset_exact", "degraded_is_bool", "attempts_positive", "all_ok"]
        return {k: int(sum(1 for c in checks if c[k])) for k in keys}

    summary = {
        "meta": {"backend": client.backend, "model": client.model, "n_eval_200": 200,
                 "n_all_900": len(texts), "max_retries": client.max_retries,
                 "evidence_definition": "text[evidence_start:evidence_end] == evidence and evidence in text",
                 "baseline_reference": {"accuracy": 0.825, "macro_f1": 0.8091,
                                         "evidence_traceable": "96/200",
                                         "source": "随附 reports/llm.md 与任务书"}},
        "first_200": {"metrics_against_noisy_labels": metrics200,
                      "checks": counts(pred_200, all_checks[:200]),
                      "source_counts": dict(Counter(r["source"] for r in pred_200)),
                      "degraded_counts": dict(Counter(str(r["degraded"]) for r in pred_200)),
                      "evidence_kind_counts": dict(Counter(r["evidence_kind"] for r in pred_200)),
                      "attempts_counts": dict(Counter(str(r["attempts"]) for r in pred_200))},
        "all_900": {"metrics_against_noisy_labels": metrics_all,
                    "checks": counts([r for _, r in all_results], all_checks),
                    "source_counts": dict(Counter(r["source"] for _, r in all_results)),
                    "degraded_counts": dict(Counter(str(r["degraded"]) for _, r in all_results)),
                    "evidence_kind_counts": dict(Counter(r["evidence_kind"] for _, r in all_results))},
        "elapsed_sec": round(time.time() - t0, 2),
    }

    # ---- 3) fault injection ----
    text = "专业代写，图书馆三楼自习包过，加微信详聊"
    good_ad = json.dumps({"label": "ad", "confidence": 0.91, "evidence": "加微信详聊"}, ensure_ascii=False)
    bad_json = "抱歉，我无法输出 JSON。"
    fake_evidence = json.dumps({"label": "ad", "confidence": 0.91, "evidence": "原文中不存在的广告证据"}, ensure_ascii=False)
    out_of_range = json.dumps({"label": "ad", "confidence": 9.9, "evidence": "加微信详聊"}, ensure_ascii=False)
    bad_label = json.dumps({"label": "spam", "confidence": 0.91, "evidence": "加微信详聊"}, ensure_ascii=False)
    normal_empty = json.dumps({"label": "normal", "confidence": 0.8, "evidence": ""}, ensure_ascii=False)
    wrapped_good = "```json\n" + good_ad + "\n```"
    scenarios = [
        run_scenario("invalid_json_then_valid", [bad_json, good_ad], text=text),
        run_scenario("bad_evidence_then_valid", [fake_evidence, good_ad], text=text),
        run_scenario("always_invalid_json", [bad_json, bad_json, bad_json], text=text),
        run_scenario("confidence_out_of_range", [out_of_range, out_of_range, out_of_range], text=text),
        run_scenario("invalid_label", [bad_label, bad_label, bad_label], text=text),
        run_scenario("code_fence_wrapped_json", [wrapped_good], text=text),
        run_scenario("normal_with_empty_model_evidence", [normal_empty], text="求问图书馆三楼自习怎么安排"),
        run_scenario("transport_unavailable", call_exc=LC.LLMUnavailable("TimeoutError: simulated offline"), text=text),
        run_scenario("invalid_output_then_transport_unavailable",
                     responses=[bad_json, LC.LLMUnavailable("TimeoutError: simulated offline")], text=text),
    ]
    with open(REPORTS / "task3_robustness.json", "w", encoding="utf-8") as f:
        json.dump(scenarios, f, ensure_ascii=False, indent=2)
    with open(REPORTS / "task3_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ---- 4) report ----
    c200 = summary["first_200"]["checks"]; call9 = summary["all_900"]["checks"]
    lines = ["# 任务 3 大模型审核模块改造（自动生成摘要）", "",
             f"- 后端：{client.backend} / {client.model}（离线规则替身；未调用真实远端模型）。",
             f"- 参数：max_retries={client.max_retries}（首次 + 最多 {client.max_retries} 次纠正重试）。",
             "- 审核输出 schema：`label, confidence, evidence, evidence_start, evidence_end, evidence_kind, source, degraded, attempts`；失败尝试额外带 `attempt_errors`。",
             "", "## 前 200 条（与基线同口径）", "",
             "| 指标 | 基线（随附报告） | 改造后 |", "|---|---:|---:|",
             f"| Accuracy | 0.825 | {metrics200['accuracy']:.4f} |",
             f"| Macro-F1 | 0.8091 | {metrics200['macro_f1']:.4f} |",
             f"| 证据可回溯 | 96/200 | {c200['evidence_is_substring']}/200 |",
             f"| 偏移量精确匹配 | — | {c200['offset_exact']}/200 |",
             f"| 证据非空 | — | {c200['evidence_nonempty']}/200 |",
             f"| schema 全字段 + 全部校验通过 | — | {c200['all_ok']}/200 |",
             f"| source 计数 | mock | {summary['first_200']['source_counts']} |",
             f"| degraded 计数 | 无此字段 | {summary['first_200']['degraded_counts']} |",
             f"| evidence_kind 分布 | — | {summary['first_200']['evidence_kind_counts']} |",
             "", "> 标签规则与基线 mock 完全一致，因此 Accuracy/Macro-F1 不变是预期结果：本任务的改造点是结构化输出、证据可追溯、重试与降级，不是提升 mock 分类精度。",
             "", "## 全部 900 条结构自检", "",
             f"- 字段/标签/置信度/证据子串/偏移/证据非空全部通过：{call9['all_ok']}/900；证据子串 {call9['evidence_is_substring']}/900，偏移精确 {call9['offset_exact']}/900。",
             f"- 来源计数：{summary['all_900']['source_counts']}；降级：{summary['all_900']['degraded_counts']}。",
             "", "## 故障注入（模拟远端返回值，非真实大模型数据）", "",
             "| 场景 | 结果 label | degraded | source | attempts | 全部校验通过 |", "|---|---|---|---:|---:|---|"]
    for s in scenarios:
        r = s["result"] or {}
        ok = s["schema_and_evidence_checks"]["all_ok"] if s["schema_and_evidence_checks"] else False
        lines.append(f"| {s['scenario']} | {r.get('label')} | {r.get('degraded')} | {r.get('source')} | {r.get('attempts')} | {ok} |")
    lines += ["", "- 解析失败/证据不在原文/置信度越界/标签非法都会触发重试；重试耗尽后返回 `degraded=true`、`source=offline_fallback` 的确定性规则结果，仍带可回溯原文证据。",
              "- 传输层不可用时立即标记降级（attempts=1），明确区分“模型结果”与“离线兜底”，不会悄悄当成模型判断。",
              "", "逐条证据见 `task3_predictions_200.csv`；完整故障注入输出见 `task3_robustness.json`。"]
    (REPORTS / "task3_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"first_200": {k: summary["first_200"][k] for k in ["metrics_against_noisy_labels", "checks", "source_counts", "evidence_kind_counts"]}, "all_900_checks": call9}, ensure_ascii=False, indent=1))
    for s in scenarios:
        r = s["result"] or {}
        print(s["scenario"], "->", {k: r.get(k) for k in ["label", "degraded", "source", "attempts", "evidence_kind", "evidence"]})
    print("done task3 elapsed", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
