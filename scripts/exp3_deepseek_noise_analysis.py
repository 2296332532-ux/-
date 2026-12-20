"""对真实 DeepSeek 的 200 条预测按标注来源（groupA 正常标注 / groupB 第二标注组噪声）分解。

只读已保存的 reports/task3_deepseek_predictions_200.csv，不会再调用 API。
输出 reports/task3_deepseek_subgroups.json。
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from exp3_llm_eval import cls_metrics  # noqa: E402

REPORTS = ROOT / "reports"

def template_semantic_label(text):
    """按 gen_data.py 的模板用词独立判断文本语义类别（不看存储标签/模型预测）。"""
    if re.search(r"有人一起吗|怎么安排|体验不错|踩过坑", text):
        return "normal"
    if re.search(r"微信|代写|刷单|返利|代理|免费领|包过|低价出售|答案|私聊", text):
        return "ad"
    if re.search(r"脑子|笑死|滚出去|丢人|也配|配问|没上过学|都不懂|都不会|搞不明白", text):
        return "abuse"
    if re.search(r"手机号|身份证|住址|钥匙", text):
        return "privacy"
    return None


def main():
    rows = list(csv.DictReader(open(REPORTS / "task3_deepseek_predictions_200.csv", encoding="utf-8-sig")))
    labels = ["abuse", "ad", "normal", "privacy"]
    by_src = {}
    for src in ["groupA", "groupB"]:
        sub = [r for r in rows if r["label_source"] == src]
        m = cls_metrics([r["true_label"] for r in sub], [r["pred_label"] for r in sub], labels)
        by_src[src] = {"n": len(sub), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                       "per_class": m["per_class"],
                       "predicted_equals_given_label": int(sum(r["pred_label"] == r["true_label"] for r in sub))}
    groupA_errors = [{"text_id": r["text_id"], "true_label": r["true_label"], "pred_label": r["pred_label"],
                      "confidence": float(r["confidence"]), "evidence": r["evidence"], "text": r["text"]}
                     for r in rows if r["label_source"] == "groupA" and r["pred_label"] != r["true_label"]]
    groupB = [{"text_id": r["text_id"], "given_label": r["true_label"], "pred_label": r["pred_label"],
               "confidence": float(r["confidence"]), "text": r["text"]}
              for r in rows if r["label_source"] == "groupB"]
    for r in rows:
        r["_semantic"] = template_semantic_label(r["text"])
    conflicts = [r for r in rows if r["_semantic"] != r["true_label"]]
    sem_metrics = cls_metrics([r["_semantic"] for r in rows], [r["pred_label"] for r in rows], labels)
    sem_confusion = {a: {b: int(sum(1 for r in rows if r["_semantic"] == a and r["pred_label"] == b)) for b in labels} for a in labels}
    groupB_semantic_ok = sum(1 for r in rows if r["label_source"] == "groupB" and r["pred_label"] == r["_semantic"])
    out = {
        "note": "gen_data.py 的设计：8% 的 groupB 文本取另一类模板但仍保留原标签，是第二标注组噪声；相对 groupB 的 stored label 打分不是模型语义错误。",
        "by_label_source": by_src,
        "template_semantic_label_rule": "独立按 gen_data.py 模板特征词判断文本语义类别，不看存储标签和模型预测",
        "stored_label_vs_template_semantic_conflicts": len(conflicts),
        "conflict_sources": dict(Counter(r["label_source"] for r in conflicts)),
        "template_semantic_metrics": sem_metrics,
        "template_semantic_confusion_matrix": sem_confusion,
        "groupB_model_matches_template_semantic": f"{groupB_semantic_ok}/{len(groupB)}",
        "groupA_errors": groupA_errors,
        "groupB_all_disagree_with_stored_label": all(x["pred_label"] != x["given_label"] for x in groupB),
        "groupB_cases": groupB,
        "overall": {"accuracy": round(sum(r["pred_label"] == r["true_label"] for r in rows) / len(rows), 4),
                    "n": len(rows)},
    }
    with open(REPORTS / "task3_deepseek_subgroups.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({"by_label_source": by_src, "template_semantic_metrics": sem_metrics,
                      "conflicts": len(conflicts), "conflict_sources": out["conflict_sources"],
                      "groupB_model_matches_template_semantic": out["groupB_model_matches_template_semantic"],
                      "groupA_errors": groupA_errors,
                      "groupB_all_disagree_with_stored_label": out["groupB_all_disagree_with_stored_label"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
