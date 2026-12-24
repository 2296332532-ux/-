"""报告关键数字与原始输出的交叉一致性检查（不调用 API，不改数据/结果）。

运行: python scripts/verify_report_numbers.py
输出: reports/consistency_check.json；全部通过退出码 0，否则打印失败项并返回 1。
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in [ROOT / "scripts", ROOT / "ml"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from exp3_llm_eval import cls_metrics  # noqa: E402
from exp3_deepseek_noise_analysis import template_semantic_label  # noqa: E402

REPORTS = ROOT / "reports"
DATA = ROOT / "data"
LABELS = ["abuse", "ad", "normal", "privacy"]
CHECKS = []


def check(name, condition, detail=""):
    CHECKS.append({"name": name, "passed": bool(condition), "detail": str(detail)})


def jload(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8-sig"))


def main():
    # ---- data audit: hashes and counts ----
    audit = jload("data_audit.json")
    hashes_ok = all(hashlib.sha256((DATA / name).read_bytes()).hexdigest() == meta["sha256"]
                    for name, meta in audit["files"].items())
    check("data_audit.sha256_matches_files", hashes_ok, list(audit["files"]))
    check("data_audit.shape", audit["sizes"]["users"] == 320 and audit["sizes"]["items"] == 60
          and audit["sizes"]["interactions"] == 5290 and audit["sizes"]["texts"] == 900
          and audit["sizes"]["social_edges"] == 971, audit["sizes"])

    # ---- task1: LR chosen must equal its row in full search CSV; KMeans argmax ----
    t1 = jload("task1_summary.json")
    lr_rows = list(csv.DictReader(open(REPORTS / "task1_lr_search.csv", encoding="utf-8-sig")))
    chosen = t1["lr_selection"]["chosen"]
    row = next(r for r in lr_rows if float(r["lr"]) == float(chosen["lr"]) and float(r["l2"]) == float(chosen["l2"]))
    check("task1.lr_chosen_matches_csv", abs(float(row["cv_macro_f1_mean"]) - chosen["cv_macro_f1_mean"]) < 1e-9
          and abs(float(row["holdout_macro_f1"]) - chosen["holdout_macro_f1"]) < 1e-9,
          {"lr": chosen["lr"], "l2": chosen["l2"], "cv_macro_f1": chosen["cv_macro_f1_mean"]})
    check("task1.lr_ties_count", t1["lr_selection"]["n_trials_tied_at_max_macro_f1"] == 40,
          t1["lr_selection"]["n_trials_tied_at_max_macro_f1"])
    kbest = max(t1["kmeans_selection"]["summary_by_k"], key=lambda r: r["silhouette_mean"])
    check("task1.kmeans_argmax_matches", t1["kmeans_selection"]["chosen_k"] == kbest["k"] == 2,
          {"chosen_k": t1["kmeans_selection"]["chosen_k"], "mean_sil": kbest["silhouette_mean"]})

    # ---- task2: main split CSV values and summary agree ----
    t2 = jload("task2_summary.json")
    m2 = {r["method"]: r for r in csv.DictReader(open(REPORTS / "task2_main_split.csv", encoding="utf-8-sig"))}
    s2 = {r["method"]: r for r in t2["main_split"]}
    check("task2.main_split_csv_summary_equal", all(
        abs(float(m2[k]["p@10"]) - float(s2[k]["p@10"])) < 1e-9 and
        abs(float(m2[k]["cold_p@10"]) - float(s2[k]["cold_p@10"])) < 1e-9 for k in m2),
        list(m2))
    check("task2.repro_values", abs(float(m2["socialmf_legacy_bug"]["p@10"]) - 0.1422) < 1e-9 and
          abs(float(m2["socialmf_legacy_bug"]["cold_p@10"]) - 0.01) < 1e-9 and
          abs(float(m2["socialmf_fixed_a0.6"]["p@10"]) - 0.1959) < 1e-9 and
          abs(float(m2["socialmf_fixed_a0.6"]["cold_p@10"]) - 0.04) < 1e-9,
          "legacy .1422/.01 -> fixed .1959/.04")
    check("task2.cs_hybrid_main_and_multi", abs(float(m2["cs_hybrid"]["cold_p@10"]) - 0.045) < 1e-9 and
          abs(t2["multisplit"][-1]["cold_p@10_mean"] - 0.048) < 1e-9,
          {"main_cold": m2["cs_hybrid"]["cold_p@10"], "multi_cold": t2["multisplit"][-1]["cold_p@10_mean"]})

    # ---- task3 mock ----
    t3 = jload("task3_summary.json")
    rows3 = list(csv.DictReader(open(REPORTS / "task3_predictions_200.csv", encoding="utf-8-sig")))
    m3 = cls_metrics([r["true_label"] for r in rows3], [r["pred_label"] for r in rows3], LABELS)
    check("task3.mock_metrics_equal_summary", m3["accuracy"] == t3["first_200"]["metrics_against_noisy_labels"]["accuracy"] == 0.825
          and m3["macro_f1"] == t3["first_200"]["metrics_against_noisy_labels"]["macro_f1"] == 0.8091, m3)
    check("task3.mock_evidence_and_schema", t3["first_200"]["checks"]["evidence_is_substring"] == 200
          and t3["first_200"]["checks"]["offset_exact"] == 200 and t3["first_200"]["checks"]["all_ok"] == 200
          and t3["all_900"]["checks"]["all_ok"] == 900, t3["first_200"]["checks"]["all_ok"])

    # ---- task3 real DeepSeek ----
    d3 = jload("task3_deepseek_summary.json")
    rowsd = list(csv.DictReader(open(REPORTS / "task3_deepseek_predictions_200.csv", encoding="utf-8-sig")))
    md = cls_metrics([r["true_label"] for r in rowsd], [r["pred_label"] for r in rowsd], LABELS)
    check("task3.deepseek_metrics_equal_summary", md["accuracy"] == d3["metrics_all_with_fallback"]["accuracy"] == 0.9
          and md["macro_f1"] == d3["metrics_all_with_fallback"]["macro_f1"] == 0.8989, md)
    check("task3.deepseek_calls_usage_degraded", d3["usage"]["api_calls"] == 202
          and d3["usage"]["usage_totals"]["total_tokens"] == 16409 and d3["degraded_count"] == 0
          and d3["source_counts"] == {"deepseek": 200}, d3["usage"]["usage_totals"])
    raw = [json.loads(l) for l in (REPORTS / "task3_deepseek_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    check("task3.raw_count_matches_attempts", len(raw) == sum(int(r["attempts"]) for r in rowsd) == 202, len(raw))
    sub = jload("task3_deepseek_subgroups.json")
    sem = cls_metrics([template_semantic_label(r["text"]) for r in rowsd], [r["pred_label"] for r in rowsd], LABELS)
    check("task3.template_semantic_metrics", sem == sub["template_semantic_metrics"]
          and sem["accuracy"] == 0.98 and sem["macro_f1"] == 0.9836, {"accuracy": sem["accuracy"], "macro_f1": sem["macro_f1"]})
    check("task3.label_noise_conflicts", sub["stored_label_vs_template_semantic_conflicts"] == 16
          and sub["conflict_sources"] == {"groupB": 16}, sub["conflict_sources"])

    # ---- task4: recompute P95 from raw samples and compare benchmark summary ----
    b4 = jload("task4_benchmark.json")
    samples = list(csv.DictReader(open(REPORTS / "task4_samples.csv", encoding="utf-8-sig")))
    for impl in ["baseline", "optimized"]:
        vals = [float(s["duration_ms"]) for s in samples if s["impl"] == impl and s["scenario"] == "direct_cold"]
        p95 = round(float(np.percentile(vals, 95)), 6)
        recorded = b4["runs"][impl]["summary"]["direct_cold"]["p95_ms"]
        check(f"task4.{impl}_direct_cold_p95_recomputed", abs(p95 - recorded) < 1e-6 and len(vals) == 510,
              {"n": len(vals), "p95_ms": p95})
    b0 = b4["runs"]["baseline"]["summary"]["direct_cold"]["p95_ms"]
    o0 = b4["runs"]["optimized"]["summary"]["direct_cold"]["p95_ms"]
    check("task4.optimization_direction", o0 < b0 and b4["comparison"]["http_batch_p95_speedup"] > 1,
          {"direct_p95_base": b0, "direct_p95_opt": o0, "speedup": round(b0 / o0, 1)})

    # ---- task5 audit summary ----
    t5 = jload("task5_explainability_audit.json")["meta"]
    check("task5.no_failed_explanations", t5["failure_count"] == 0 and t5["total_recommendations_audited"] == 3079
          and t5["audit_evidence_ok"] == 900 and t5["audit_evidence_checked"] == 900, t5["total_recommendations_audited"])
    check("task5.ui_static_checks", all(t5["ui_static_checks"].values()), t5["ui_static_checks"])

    failed = [c for c in CHECKS if not c["passed"]]
    out = {"all_passed": len(failed) == 0, "n_checks": len(CHECKS), "failed": [c["name"] for c in failed],
           "checks": CHECKS, "note": "Read-only cross-check of summary JSON/CSV/raw outputs; does not call the DeepSeek API."}
    (REPORTS / "consistency_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"all_passed": out["all_passed"], "n_checks": out["n_checks"], "failed": out["failed"]}, ensure_ascii=False))
    if failed:
        for c in failed:
            print("FAIL", c["name"], c["detail"])
        raise SystemExit(1)
    print("all report-number consistency checks passed")


if __name__ == "__main__":
    main()
