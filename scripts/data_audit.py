"""数据说明书自动审计（只读原始 data/，不修改数据）。

运行: python scripts/data_audit.py
输出: reports/data_audit.json, reports/data_audit.md
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))
import data as D  # noqa: E402

DATA = ROOT / "data"
REPORTS = ROOT / "reports"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe_counts(a):
    a = np.asarray(a, dtype=float)
    return {"min": float(a.min()), "max": float(a.max()), "mean": round(float(a.mean()), 4),
            "median": float(np.median(a)), "p25": float(np.percentile(a, 25)),
            "p75": float(np.percentile(a, 75)), "std": round(float(a.std()), 4)}


def main():
    d = D.load_all(str(DATA))
    users, items, inter, texts, social, ctx = (d[k] for k in ["users", "items", "inter", "texts", "social", "context"])
    n_u, n_i = len(users), len(items)
    R = D.build_matrix(inter, n_u, n_i)
    user_counts = R.sum(axis=1)
    item_counts = R.sum(axis=0)
    noise = Counter(r["is_noise"] for r in inter)
    action = Counter(r["action"] for r in inter)
    labels = Counter(t["label"] for t in texts)
    source = Counter(t["label_source"] for t in texts)
    crosstab = {}
    for lab in sorted(labels):
        crosstab[lab] = {s: int(sum(1 for t in texts if t["label"] == lab and t["label_source"] == s))
                        for s in sorted(source)}
    deg = Counter()
    for e in social:
        deg[e["src"]] += 1; deg[e["dst"]] += 1
    weights = np.array([float(e["weight"]) for e in social])
    ctx_aligned = all(c["user_id"] == i["user_id"] and c["item_id"] == i["item_id"] and c["hour"] == i["hour"]
                      for c, i in zip(ctx, inter)) and len(ctx) == len(inter)
    hours = np.array([int(r["hour"]) for r in ctx])
    devices = Counter(r["device"] for r in ctx)
    is_weekend = Counter(int(r["is_weekend"]) for r in ctx)
    audit = {
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
                  for p in sorted(DATA.glob("*.csv"))},
        "sizes": {"users": n_u, "items": n_i, "interactions": len(inter),
                  "texts": len(texts), "social_edges": len(social), "context_rows": len(ctx),
                  "R_nonzero": int((R > 0).sum()), "R_density": round(float((R > 0).mean()), 6)},
        "users": {"dept_counts": dict(Counter(u["dept"] for u in users)),
                  "device_counts": dict(Counter(u["device"] for u in users)),
                  "group_counts": dict(Counter(str(u["group_id"]) for u in users)),
                  "signup_day_min": min(int(u["signup_day"]) for u in users),
                  "signup_day_max": max(int(u["signup_day"]) for u in users)},
        "items": {"category_counts": dict(Counter(it["category"] for it in items)),
                  "unique_titles": len({it["title"] for it in items})},
        "interactions": {"is_noise_counts": dict(noise),
                         "noise_rate": round(float(noise.get("1", 0) / len(inter)), 4),
                         "actions": dict(action),
                         "user_interaction_counts": describe_counts(user_counts),
                         "item_interaction_counts": describe_counts(item_counts),
                         "users_zero_history": int((user_counts == 0).sum()),
                         "users_lt3_history": int((user_counts < 3).sum()),
                         "all_unique": len(inter) == int((R > 0).sum())},
        "texts": {"label_counts": {k: int(v) for k, v in sorted(labels.items())},
                  "label_source_counts": dict(source),
                  "label_by_source": crosstab,
                  "char_length": describe_counts([len(t["text"]) for t in texts]),
                  "unique_texts": len({t["text"] for t in texts})},
        "social": {"edges": len(social), "weight": describe_counts(weights),
                   "degree": describe_counts([deg[u["user_id"]] for u in users]),
                   "users_with_degree0": int(sum(1 for u in users if deg[u["user_id"]] == 0)),
                   "max_degree": int(max(deg.values()))},
        "context": {"aligned_with_interactions_by_row": bool(ctx_aligned),
                    "device_counts": dict(devices),
                    "hour_min": int(hours.min()), "hour_max": int(hours.max()),
                    "is_weekend_counts": {str(k): v for k, v in is_weekend.items()},
                    "note": "生成器里 context.is_weekend = int(hour >= 18)，实际表示晚间而非周末；保留原列不改数据。"},
        "data_generator_default_seed": 20260101,
    }
    with open(REPORTS / "data_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    s = audit["sizes"]; ic = audit["interactions"]
    lines = ["# 数据说明书（自动审计摘要）", "",
             "- 数据源：`data/` 六份原始合成 CSV，未改动；本文件由 `python scripts/data_audit.py` 生成。",
             f"- 规模：{s['users']} 用户 × {s['items']} 内容，{s['interactions']} 条交互（唯一交互 {s['R_nonzero']}，密度 {s['R_density']:.4f}），{s['texts']} 条文本，{s['social_edges']} 条社交边，{s['context_rows']} 条情境记录。",
             f"- 交互噪声标记 is_noise=1：{ic['is_noise_counts'].get('1', 0)} 条（{ic['noise_rate'] * 100:.1f}%）；action 分布：{ic['actions']}。",
             f"- 每用户交互数：min {ic['user_interaction_counts']['min']:.0f}，median {ic['user_interaction_counts']['median']:.0f}，mean {ic['user_interaction_counts']['mean']:.2f}，max {ic['user_interaction_counts']['max']:.0f}；0 历史用户 {ic['users_zero_history']} 人，<3 历史 {ic['users_lt3_history']} 人（长尾分布）。",
             f"- 文本标签：{audit['texts']['label_counts']}；标注来源：{audit['texts']['label_source_counts']}。",
             f"- 社交网络：{len(social)} 条边、平均度 {audit['social']['degree']['mean']:.2f}、最大度 {audit['social']['max_degree']}、孤立用户 {audit['social']['users_with_degree0']} 人；权重均值 {audit['social']['weight']['mean']:.3f}。",
             f"- D4 对齐检查（逐行 user/item/hour）：{ctx_aligned}。注意 `is_weekend` 实际由 hour≥18 生成（生成器命名如此），表示是否晚间，不应当作真实周末特征使用；本审计未改数据。",
             "", "## 数据文件 SHA-256", "",
             "| 文件 | bytes | SHA-256 |", "|---|---:|---|"]
    for name, meta in audit["files"].items():
        lines.append(f"| {name} | {meta['bytes']} | `{meta['sha256']}` |")
    lines += ["", "完整分组统计见 `data_audit.json`。", ""]
    (REPORTS / "data_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"sizes": s, "interactions": ic, "texts": audit["texts"]["label_counts"],
                      "label_source": audit["texts"]["label_source_counts"],
                      "social_degree_mean": audit["social"]["degree"]["mean"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
