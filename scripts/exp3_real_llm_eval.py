"""任务 3 真实大模型实测：用环境变量配置的 OpenAI 兼容后端跑前 200 条。

用法（PowerShell，API key 只放在环境变量里，不写入仓库/报告）:
    $env:LLM_BACKEND="deepseek"; $env:LLM_MODEL="deepseek-chat"; $env:LLM_API_KEY="sk-..."
    python scripts/exp3_real_llm_eval.py --limit 200 --prefix task3_deepseek

输出:
    reports/<prefix>_predictions_200.csv
    reports/<prefix>_summary.json
    reports/<prefix>_report.md
    reports/<prefix>_raw.jsonl   （每次 API 原始返回，供审计；不含密钥）
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in [ROOT / "ml", ROOT / "scripts"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import data as D  # noqa: E402
import llm_client as LC  # noqa: E402
from exp3_llm_eval import check_result, cls_metrics  # noqa: E402

REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)


class RecordingClient(LC.LLMClient):
    """在真实客户端上记录每次 API 原始返回（不记录密钥）。"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.raw_log = []

    def _call(self, messages, temperature=0.2, max_tokens=512):
        raw = super()._call(messages, temperature, max_tokens)
        self.raw_log.append({"ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                             "index": self.calls, "raw": raw})
        return raw


def pct(values, q):
    import numpy as np
    return round(float(np.percentile(np.asarray(values, dtype=float), q)), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--max-network-retries", type=int, default=2)
    args = ap.parse_args()
    backend = (args.backend or os.getenv("LLM_BACKEND", "mock")).lower()
    if backend == "mock":
        raise SystemExit("此脚本用于真实远端模型；请设置 LLM_BACKEND=deepseek/dashscope/... 和 LLM_API_KEY")
    if not os.getenv("LLM_API_KEY") and backend != "ollama":
        raise SystemExit("未在环境变量 LLM_API_KEY 中提供密钥（不会从命令行参数/仓库读取）")
    prefix = args.prefix or f"task3_{backend}"
    client = RecordingClient(backend=backend, model=args.model, timeout=args.timeout,
                             max_retries=args.max_retries)
    print(f"backend={client.backend} model={client.model} base_url={client.base_url} limit={args.limit}")
    d = D.load_all(str(ROOT / "data"))
    texts = d["texts"][:args.limit]
    labels = sorted({t["label"] for t in texts})
    rows = []
    raw_path = REPORTS / f"{prefix}_raw.jsonl"
    raw_path.write_text("", encoding="utf-8")  # 每次运行重新记录原始返回
    t_all = time.time()
    prev_raw_count = 0
    for n, t in enumerate(texts, 1):
        net_retries = 0
        while True:
            calls_before = client.calls
            t0 = time.perf_counter()
            res = client.moderate(t["text"])
            latency = time.perf_counter() - t0
            api_calls = client.calls - calls_before
            errs = res.get("attempt_errors", [])
            is_transport = res.get("degraded") and any("transport_error" in e for e in errs)
            if is_transport and net_retries < args.max_network_retries:
                net_retries += 1
                print(f"  [transport retry {net_retries}] text_id={t['text_id']} {errs[-1][:100]}", flush=True)
                time.sleep(min(2 ** net_retries, 8))
                continue
            break
        chk = check_result(t["text"], res)
        rows.append({"text_id": t["text_id"], "true_label": t["label"],
                     "label_source": t.get("label_source", ""), "pred_label": res["label"],
                     "confidence": res["confidence"], "evidence": res["evidence"],
                     "evidence_start": res["evidence_start"], "evidence_end": res["evidence_end"],
                     "evidence_kind": res["evidence_kind"], "source": res["source"],
                     "degraded": res["degraded"], "attempts": res["attempts"],
                     "api_calls": api_calls, "transport_retries": net_retries,
                     "latency_sec": round(latency, 3),
                     "all_checks_ok": chk["all_ok"], "text": t["text"]})
        # append raw responses for this item
        with open(raw_path, "a", encoding="utf-8") as rf:
            for entry in client.raw_log[prev_raw_count:]:
                entry2 = dict(entry); entry2["text_id"] = t["text_id"]
                rf.write(json.dumps(entry2, ensure_ascii=False) + "\n")
            prev_raw_count = len(client.raw_log)
        if n % 10 == 0 or n == len(texts):
            print(f"[{n}/{len(texts)}] elapsed={time.time()-t_all:.1f}s calls={client.calls} "
                  f"degraded={sum(1 for r in rows if r['degraded'])}", flush=True)

    out_csv = REPORTS / f"{prefix}_predictions_200.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    y_true = [r["true_label"] for r in rows]; y_pred = [r["pred_label"] for r in rows]
    metrics_all = cls_metrics(y_true, y_pred, labels)
    # 只用非降级（真正模型成功输出）子集
    ok_rows = [r for r in rows if not r["degraded"]]
    metrics_model_only = cls_metrics([r["true_label"] for r in ok_rows],
                                     [r["pred_label"] for r in ok_rows], labels) if ok_rows else None
    checks = {}
    for key in ["schema_keys_present", "label_valid", "confidence_valid", "evidence_nonempty",
                "evidence_is_substring", "offset_exact", "all_ok"]:
        checks[key] = int(sum(1 for r in rows if check_result(r["text"], {
            "label": r["pred_label"], "confidence": r["confidence"], "evidence": r["evidence"],
            "evidence_start": r["evidence_start"], "evidence_end": r["evidence_end"],
            "evidence_kind": r["evidence_kind"], "source": r["source"], "degraded": r["degraded"],
            "attempts": r["attempts"]})[key]))
    # confusion matrix rows=true labels, cols=pred labels
    cm = {yl: {pl: int(sum(1 for y, p in zip(y_true, y_pred) if y == yl and p == pl)) for pl in labels}
          for yl in labels}
    lat = [r["latency_sec"] for r in rows]
    usage = dict(client.usage_totals)
    summary = {
        "meta": {"backend": client.backend, "model_requested": client.model,
                 "model_response": client.last_response_model, "base_url": client.base_url,
                 "limit": len(texts), "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                 "max_retries": args.max_retries, "timeout_sec": args.timeout,
                 "note": "API key was supplied only via the LLM_API_KEY environment variable and is not stored in this repository.",
                 "labels": labels, "label_noise_note": "数据含约8%第二标注组噪声；Accuracy/Macro-F1 是相对带噪标签的指标。"},
        "usage": {"api_calls": client.calls, "usage_totals": usage,
                  "elapsed_sec": round(time.time() - t_all, 2)},
        "latency_sec": {"mean": round(sum(lat) / len(lat), 3), "p50": pct(lat, 50),
                        "p95": pct(lat, 95), "min": min(lat), "max": max(lat)},
        "metrics_all_with_fallback": metrics_all,
        "metrics_non_degraded_model_only": metrics_model_only,
        "non_degraded_count": len(ok_rows),
        "degraded_count": sum(1 for r in rows if r["degraded"]),
        "source_counts": dict(Counter(r["source"] for r in rows)),
        "degraded_counts": dict(Counter(str(r["degraded"]) for r in rows)),
        "attempts_counts": dict(Counter(str(r["attempts"]) for r in rows)),
        "evidence_kind_counts": dict(Counter(r["evidence_kind"] for r in rows)),
        "transport_retries_total": sum(r["transport_retries"] for r in rows),
        "checks": checks,
        "confusion_matrix": cm,
    }
    with open(REPORTS / f"{prefix}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = [f"# 任务 3 真实大模型实测：{client.backend} / {client.model}", "",
             f"- 时间：{summary['meta']['timestamp']}；真实 OpenAI 兼容 API：`{client.base_url}/chat/completions`；响应模型 `{client.last_response_model}`。",
             f"- 样本：与基线同口径的前 {len(texts)} 条带噪标签文本（未修标签）。API key 只从环境变量读取，未写入仓库或报告。",
             f"- API 调用次数：{client.calls}（200 条平均 {client.calls/len(texts):.2f} 次/条，重试来自解析/schema/证据校验失败）；总耗时 {summary['usage']['elapsed_sec']}s；单条延迟均值 {summary['latency_sec']['mean']}s，P50 {summary['latency_sec']['p50']}s，P95 {summary['latency_sec']['p95']}s。",
             f"- Token 用量（API 返回的 usage 累加）：{usage}。",
             "", "## 真实模型指标（前 200 条，相对带噪标签）", "",
             "| 指标 | 原 mock 基线 | 本次真实 DeepSeek |", "|---|---:|---:|",
             f"| Accuracy | 0.825 | **{metrics_all['accuracy']:.4f}** |",
             f"| Macro-F1 | 0.8091 | **{metrics_all['macro_f1']:.4f}** |",
             f"| 成功真实模型结果 / 200 | 200（mock） | {len(ok_rows)} |",
             f"| 降级为离线规则 | 0 | {summary['degraded_count']} |",
             f"| 证据可回溯（非空且在原文） | 200/200（改造后） | {checks['evidence_is_substring']}/200 |",
             f"| 偏移精确匹配 | 200/200 | {checks['offset_exact']}/200 |",
             f"| schema 全字段通过 | 200/200 | {checks['all_ok']}/200 |",
             f"| source 计数 | mock | {summary['source_counts']} |",
             f"| attempts 计数 | 1×200 | {summary['attempts_counts']} |",
             f"| evidence_kind 分布 | — | {summary['evidence_kind_counts']} |",
             "", "## 分类别指标（真实模型）", "",
             "| 类别 | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
    for c in labels:
        m = metrics_all["per_class"][c]
        lines.append(f"| {c} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']} |")
    lines += ["", "## 混淆矩阵（行=真实标签，列=预测标签）", "",
              "| 真实\\预测 | " + " | ".join(labels) + " |", "|---|" + "---:|" * len(labels)]
    for yl in labels:
        lines.append(f"| {yl} | " + " | ".join(str(cm[yl][pl]) for pl in labels) + " |")
    lines += ["", "## 说明", "",
              f"- 非降级模型成功结果子集（{len(ok_rows)} 条）的 Accuracy/Macro-F1：{metrics_model_only['accuracy'] if metrics_model_only else 'NA'} / {metrics_model_only['macro_f1'] if metrics_model_only else 'NA'}。",
              f"- 解析失败重试：attempts>1 的条目 {sum(1 for r in rows if r['attempts'] > 1)} 条；耗尽重试降级 {summary['degraded_count']} 条；传输层重试 {summary['transport_retries_total']} 次。",
              "- 真实模型返回的 evidence 先经严格原文子串校验；最终输出可能用本地规则定位到含触发词的小句（evidence_kind=violation），或采用模型合法引用（model_quote） / normal 原文摘录。",
              "- 原始每次模型返回保存在 `" + raw_path.name + "`；逐条预测见 `" + out_csv.name + "`；JSON 汇总见 `" + f"{prefix}_summary.json" + "`。"]
    (REPORTS / f"{prefix}_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("done", json.dumps({"accuracy": metrics_all["accuracy"], "macro_f1": metrics_all["macro_f1"],
                              "degraded": summary["degraded_count"], "calls": client.calls,
                              "usage": usage, "latency": summary["latency_sec"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
