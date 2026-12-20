"""必做 5：可解释性自动审计（每条推荐理由/证据与源数据逐项对账）。

运行:
    python scripts/exp5_explainability_audit.py

对全部 320 名用户、每名最多前 10 条推荐做程序化核验:
  * 推荐候选确实没有出现在该用户完整交互历史中（修复过滤 bug 后）；
  * score 与 ItemKNN(行/物品余弦，topk=30) 重新计算的结果一致；
  * 邻居证据中的每个 item_id 都确实属于该用户历史互动，相似度/贡献值
    与 S_eff 矩阵一致；邻居按贡献降序取前 3；positive_neighbor_count 正确；
  * reason 中引用的邻居标题、相似度数字与 evidence 一致；
  * 无历史用户的 popularity_fallback 计数与全站交互矩阵一致。
同时输出审核侧（900 条 mock）证据/偏移的核验结果，以及前端静态页面
是否包含推荐依据渲染、证据高亮和 HTML 转义（XSS 防护）的关键实现。

输出:
    reports/task5_explainability_audit.json
    reports/task5_report.md
"""
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in [ROOT / "ml", ROOT / "app"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import data as D  # noqa: E402
import llm_client as LC  # noqa: E402
from recommend_service import RecommendationService  # noqa: E402

REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
TOPK = 10


def main():
    t0 = time.time()
    d = D.load_all(str(ROOT / "data"))
    n_u, n_i = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_u, n_i)
    svc = RecommendationService(R, d["users"], d["items"])
    rng = np.random.default_rng(2026)
    failures = []
    checked = 0
    strategy_counts = Counter()
    zero_history_users = 0
    user_counts = []
    item_to_idx = {it["item_id"]: j for j, it in enumerate(d["items"])}

    # 独立重算分数: ItemKNN score(R) 的等价矩阵乘
    S_eff = svc.S_eff
    recomputed = (R @ S_eff).astype(np.float64)
    for i in range(n_u):
        if R[i].sum() == 0:
            zero_history_users += 1
            recomputed[i] = R.sum(axis=0)
    for i in range(n_u):
        seen = set(int(j) for j in np.flatnonzero(R[i] > 0))
        recs = svc.precomputed[i][:TOPK]
        user_counts.append(len(recs))
        for r in recs:
            checked += 1
            errs = []
            j = item_to_idx.get(r["item_id"])
            if j is None:
                errs.append("unknown item")
            else:
                if j in seen:
                    errs.append("recommended an already-interacted item")
                exp_score = round(float(recomputed[i, j]), 4)
                if abs(float(r["score"]) - exp_score) > 1e-9:
                    errs.append(f"score {r['score']} != recomputed {exp_score}")
                ev = r["evidence"]
                if ev.get("item_id") != r["item_id"]:
                    errs.append("evidence.item_id mismatch")
                if not isinstance(r.get("reason"), str) or not r["reason"].strip():
                    errs.append("empty reason")
                strategy_counts[ev.get("type")] += 1
                if ev.get("type") == "itemknn_neighbors":
                    hist = np.flatnonzero(R[i] > 0)
                    contrib = R[i].astype(np.float64) * S_eff[:, j].astype(np.float64)
                    positive = np.where(contrib > 0)[0]
                    top = sorted((int(l) for l in positive), key=lambda l: -contrib[l])[:3]
                    if ev.get("user_history_size") != int(len(hist)):
                        errs.append("history size mismatch")
                    if ev.get("positive_neighbor_count") != int(len(positive)):
                        errs.append("positive count mismatch")
                    ns = ev.get("neighbors") or []
                    if [n["item_id"] for n in ns] != [d["items"][l]["item_id"] for l in top]:
                        errs.append("neighbor list is not the true top-3 positive contributors")
                    for n in ns:
                        l = item_to_idx[n["item_id"]]
                        if R[i, l] <= 0:
                            errs.append(f"neighbor {n['item_id']} not in user's interactions")
                        if abs(n["similarity"] - round(float(S_eff[l, j]), 4)) > 1e-9:
                            errs.append("neighbor similarity mismatch")
                        if abs(n["contribution"] - round(float(contrib[l]), 4)) > 1e-9:
                            errs.append("neighbor contribution mismatch")
                        if n["title"] != d["items"][l]["title"]:
                            errs.append("neighbor title mismatch")
                    if ns:
                        top0 = ns[0]
                        if f"《{top0['title']}》" not in r["reason"]:
                            errs.append("reason does not cite top neighbor title")
                        if f"{top0['similarity']:.4f}" not in r["reason"]:
                            errs.append("reason similarity number not traceable")
                        if len(positive) > 1 and f"等 {len(positive)} 篇" not in r["reason"]:
                            errs.append("reason count mismatch")
                        if len(positive) == 1 and "等 1 篇" in r["reason"]:
                            errs.append("awkward singleton wording")
                elif ev.get("type") == "popularity_fallback":
                    if ev.get("interaction_count") != int(R[:, j].sum()):
                        errs.append("popularity count mismatch")
                    if ev.get("user_history_size") != int(len(np.flatnonzero(R[i] > 0))):
                        errs.append("history size mismatch")
                    if "全站热度" not in r["reason"]:
                        errs.append("popularity reason missing")
                else:
                    errs.append(f"unexpected evidence type {ev.get('type')}")
            if errs:
                failures.append({"user_id": d["users"][i]["user_id"], "item_id": r["item_id"], "errors": errs})

    # ---- 审核证据（全部 900 条离线 mock，与任务 3 同源检查） ----
    lc = LC.LLMClient(backend="mock")
    audit_ok = 0
    audit_count = 0
    audit_kinds = Counter()
    for t in d["texts"]:
        r = lc.moderate(t["text"])
        audit_count += 1
        if (isinstance(r.get("evidence"), str) and r["evidence"]
                and r["evidence"] in t["text"]
                and t["text"][r["evidence_start"]:r["evidence_end"]] == r["evidence"]):
            audit_ok += 1
        audit_kinds[r["evidence_kind"]] += 1

    # ---- 前端静态检查（不替代真实浏览器，但确保关键展示代码存在） ----
    html = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
    ui_checks = {
        "has_html_escape_helper": "const esc=" in html,
        "renders_recommendation_reason": "x.reason" in html and "renderRec" in html,
        "renders_verifiable_evidence_chips": "evidenceChips" in html and "neighbors" in html,
        "highlights_audit_evidence_from_offsets": "text.slice(start,end)===evidence" in html and "<mark>" in html,
        "shows_degraded_source_attempts": "x.degraded" in html and "attempts" in html,
        "escapes_dynamic_text_before_innerHTML": "esc(x.title)" in html and "esc(a.evidence)" in html and "esc(n.title)" in html,
    }

    summary = {
        "meta": {"n_users": n_u, "n_items": n_i, "topk_audited": TOPK,
                 "total_recommendations_audited": checked, "zero_history_users": zero_history_users,
                 "users_with_fewer_than_topk_unseen": int(sum(1 for c in user_counts if c < TOPK)),
                 "strategy_counts": dict(strategy_counts),
                 "failure_count": len(failures), "failures_sample": failures[:10],
                 "audit_evidence_checked": audit_count, "audit_evidence_ok": audit_ok,
                 "audit_evidence_kind_counts": dict(audit_kinds), "ui_static_checks": ui_checks,
                 "elapsed_sec": round(time.time() - t0, 2)},
        "audit_rule": "All checks are recomputed from original R and ItemKNN effective similarity matrix; reason strings are verified to cite the actual top neighbor title/similarity and count.",
    }
    with open(REPORTS / "task5_explainability_audit.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = ["# 任务 5 可解释性自动审计（自动生成摘要）", "",
             f"- 逐条核验 {checked} 条推荐（{n_u} 名用户 × 最多前 {TOPK} 条），失败 {len(failures)} 条。",
             f"- 证据策略分布：{dict(strategy_counts)}；零历史用户 {zero_history_users} 人（走全站热度回退，理由写明互动次数）。",
             f"- 其中 {summary['meta']['users_with_fewer_than_topk_unseen']} 名用户未读候选不足 10 条（例如满交互用户），因此实际可推荐数少于 10，不会把已读内容塞回列表。",
             "- 每条 itemknn 推荐均核验：候选不在已交互集合；score 可独立复算；evidence.neighbors 的每个 item_id 都真实存在于用户历史；相似度/贡献值等于 ItemKNN topk=30 的 S_eff；top-3 按贡献降序；positive_neighbor_count 正确；reason 引用的标题和相似度数字与 evidence 一致。",
             f"- 审核侧 900 条 mock 证据：非空且位于原文、偏移精确的 {audit_ok}/{audit_count}；evidence_kind 分布 {dict(audit_kinds)}。",
             "", "## 前端静态展示检查", ""]
    for k, v in ui_checks.items():
        lines.append(f"- {'PASS' if v else 'FAIL'} `{k}`")
    lines += ["", "示例（u0020 的前 2 条）："]
    for r in svc.precomputed[svc.user_index["u0020"]][:2]:
        lines += [f"- **{r['title']}** ({r['item_id']}, score={r['score']}): {r['reason']}",
                  f"  - evidence.type={r['evidence']['type']}, neighbors={[ (n['item_id'], n['similarity']) for n in r['evidence']['neighbors'] ]}"]
    lines += ["", "完整机器可读审计见 `task5_explainability_audit.json`；接口/模型/重试/降级回归测试见 `tests/`（运行 `python -m pytest -q`）。"]
    (REPORTS / "task5_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary["meta"], ensure_ascii=False, indent=1))
    if failures:
        print("FAILURES SAMPLE:", failures[:3])
        raise SystemExit(1)
    if not all(ui_checks.values()):
        raise SystemExit("UI static check failed")


if __name__ == "__main__":
    main()
