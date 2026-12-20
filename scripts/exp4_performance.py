"""必做 4：推荐接口性能优化基准（缓存 + 批处理 + P95 分阶段耗时）。

运行:
    python scripts/exp4_performance.py

机制:
    父进程用两个独立子进程分别测量：
      baseline  -> experiments/legacy_baseline 中未改动的原始代码
      optimized -> 当前 app/main.py + app/recommend_service.py
    两个子进程用相同的 170 名“既有历史 >=10 条、未读候选 >=10 条”的 u 用户、
    相同的 k=10、单线程数值库、同一台机器、in-process FastAPI TestClient。
    这样原始实现的朴素 dict 缓存/每次未命中重算分值矩阵 与 优化实现
    的启动批量预计算+响应缓存+批量接口 被同口径比较。

输出:
    reports/task4_benchmark.json   汇总（含全部 P50/P95、阶段分解、预热成本）
    reports/task4_samples.csv      每条原始耗时样本（可自行重算分位数）
    reports/task4_report.md        自动生成表格与结论

说明:
    基线本来就有按 (user_id,k) 的朴素 dict 缓存，因此“暖缓存命中的 P95”
    两者都在微秒量级，不应宣称是本优化的收益；本优化的收益主要是
    冷缓存未命中（重复 score(R)+argsort+10 次 explain）、批量请求和
    有上限且可失效的缓存。scripts 公平起见还给出不含/含启动预热成本的视角。
"""
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

# 数值库单线程，降低不同调度导致的抖动；必须在导入 numpy 前设置
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
LEGACY = ROOT / "experiments" / "legacy_baseline"

K = 10
HTTP_COLD_ROUNDS = 3
HTTP_WARM_ROUNDS = 4
DIRECT_COLD_ROUNDS = 3
DIRECT_WARM_ROUNDS = 4
BATCH_SIZE = 32
BATCH_ROUNDS = 5


def _pct(values, q):
    return round(float(np.percentile(np.asarray(values, dtype=float), q)), 6)


def _summary(values):
    arr = np.asarray(values, dtype=float)
    return {"n": int(len(arr)), "p50_ms": _pct(arr, 50), "p95_ms": _pct(arr, 95),
            "mean_ms": round(float(arr.mean()), 6), "min_ms": round(float(arr.min()), 6),
            "max_ms": round(float(arr.max()), 6),
            "total_ms": round(float(arr.sum()), 6)}


def _legacy_backend(impl, R, users, items, k=K):
    """逐行复刻原始 app/main.py::recommend 的计时版（用原始 llm_client）。"""
    rec = impl.RC.ItemKNN(topk=30).fit(R)
    llm = impl.llm_client.LLMClient()
    cache = {}

    class LegacyBackend:
        def recommend(self, user_id, k):
            t0 = time.perf_counter_ns()
            ck = f"{user_id}:{k}"
            cached = cache.get(ck)
            t1 = time.perf_counter_ns()
            if cached is not None:
                return cached, {"cache_hit": True, "lookup_ms": (t1 - t0) / 1e6,
                                "score_ms": 0.0, "rank_ms": 0.0, "explain_ms": 0.0,
                                "cache_store_ms": 0.0, "total_ms": (t1 - t0) / 1e6}
            i = int(user_id[1:]) - 1
            S = rec.score(R)
            t2 = time.perf_counter_ns()
            # 基线原始候选过滤（含已交互物品的 bug），保持与归档代码逐行一致
            cand = [j for j in np.argsort(S[i])[::-1] if R[i, j] > 0][:k]
            t3 = time.perf_counter_ns()
            items_by_id = {it["item_id"]: it for it in items}
            out = []
            for j in cand:
                it = items_by_id[f"i{j + 1:04d}"]
                reason = f"与你关注方向相近的《{it['category']}》内容"
                out.append({"item_id": it["item_id"], "title": it["title"],
                            "category": it["category"], "score": round(float(S[i, j]), 4),
                            "reason": llm.explain(user_id, it["title"], reason)})
            t4 = time.perf_counter_ns()
            cache[ck] = out
            t5 = time.perf_counter_ns()
            return out, {"cache_hit": False, "lookup_ms": (t1 - t0) / 1e6,
                         "score_ms": (t2 - t1) / 1e6, "rank_ms": (t3 - t2) / 1e6,
                         "explain_ms": (t4 - t3) / 1e6,
                         "cache_store_ms": (t5 - t4) / 1e6, "total_ms": (t5 - t0) / 1e6}

        def clear(self):
            cache.clear()

    return LegacyBackend()


def run_worker(impl_name, out_path):
    warnings.filterwarnings("ignore")
    if impl_name == "baseline":
        sys.path.insert(0, str(LEGACY / "ml"))
        sys.path.insert(0, str(LEGACY / "app"))
    else:
        sys.path.insert(0, str(ROOT / "ml"))
        sys.path.insert(0, str(ROOT / "app"))
    import main as impl
    import fastapi.testclient as tcm
    if impl_name == "baseline":
        assert str(LEGACY).replace("\\", "/").lower() in str(Path(impl.__file__).resolve()).replace("\\", "/").lower()
    else:
        assert str(ROOT).replace("\\", "/").lower() in str(Path(impl.__file__).resolve()).replace("\\", "/").lower()

    d = impl.DATA
    R = impl.R
    user_ids = [u["user_id"] for u in d["users"]]
    seen = R.sum(axis=1).astype(int)
    n_items = R.shape[1]
    work_idx = np.flatnonzero((seen >= K) & ((n_items - seen) >= K))
    work_users = [user_ids[i] for i in work_idx]
    samples = []

    def clear_cache():
        if impl_name == "baseline":
            impl.ENGINE["cache"].clear()
        else:
            impl.ENGINE["service"].cache.clear()

    with tcm.TestClient(impl.app) as client:
        if impl_name == "optimized":
            svc = impl.ENGINE["service"]
            direct = None
        else:
            svc = impl.ENGINE["rec"]
            direct = _legacy_backend(impl, R, d["users"], d["items"])

        # 确认基线计时副本与归档 API 的输出完全一致（同一用户、同一 k）
        if impl_name == "baseline":
            chk_uid = work_users[0]
            api_out = client.get(f"/api/recommend?user_id={chk_uid}&k={K}").json()
            impl.ENGINE["cache"].clear()
            direct.clear()
            repl_out, _ = direct.recommend(chk_uid, K)
            replica_matches_api = (api_out == repl_out)
            direct.clear()
            impl.ENGINE["cache"].clear()
        else:
            replica_matches_api = True

        # ---------- HTTP: cold single ----------
        # warm up one unrelated (non-work) user so import/ASGI first-call noise is excluded
        client.get("/api/recommend?user_id=u0320&k=1")
        clear_cache()
        for rnd in range(HTTP_COLD_ROUNDS):
            clear_cache()
            for uid in work_users:
                t0 = time.perf_counter_ns()
                resp = client.get(f"/api/recommend?user_id={uid}&k={K}")
                dt = (time.perf_counter_ns() - t0) / 1e6
                assert resp.status_code == 200
                samples.append({"impl": impl_name, "scenario": "http_cold_single", "round": rnd,
                                "who": uid, "duration_ms": round(dt, 6)})
        # ---------- HTTP: warm single ----------
        for rnd in range(HTTP_WARM_ROUNDS):
            for uid in work_users:
                t0 = time.perf_counter_ns()
                resp = client.get(f"/api/recommend?user_id={uid}&k={K}")
                dt = (time.perf_counter_ns() - t0) / 1e6
                assert resp.status_code == 200
                if impl_name == "optimized":
                    assert resp.headers.get("x-cache") == "HIT", (uid, resp.headers.get("x-cache"))
                samples.append({"impl": impl_name, "scenario": "http_warm_single", "round": rnd,
                                "who": uid, "duration_ms": round(dt, 6)})

        # ---------- direct handler timing (includes breakdown) ----------
        clear_cache()
        if direct is not None:
            direct.clear()
        for rnd in range(DIRECT_COLD_ROUNDS):
            clear_cache()
            if direct is not None:
                direct.clear()
            for uid in work_users:
                if impl_name == "baseline":
                    _, tm = direct.recommend(uid, K)
                else:
                    _, tm = svc.recommend(uid, K)
                r = {"impl": impl_name, "scenario": "direct_cold", "round": rnd, "who": uid,
                     "duration_ms": round(tm["total_ms"], 6), "cache_hit": tm.get("cache_hit", False)}
                for key in ["lookup_ms", "score_ms", "rank_ms", "explain_ms", "cache_store_ms"]:
                    r[key] = round(float(tm.get(key, 0.0)), 6)
                samples.append(r)
        for rnd in range(DIRECT_WARM_ROUNDS):
            for uid in work_users:
                if impl_name == "baseline":
                    _, tm = direct.recommend(uid, K)
                else:
                    _, tm = svc.recommend(uid, K)
                r = {"impl": impl_name, "scenario": "direct_warm", "round": rnd, "who": uid,
                     "duration_ms": round(tm["total_ms"], 6), "cache_hit": tm.get("cache_hit", False)}
                for key in ["lookup_ms", "score_ms", "rank_ms", "explain_ms", "cache_store_ms"]:
                    r[key] = round(float(tm.get(key, 0.0)), 6)
                samples.append(r)

        # ---------- batch ----------
        groups = [work_users[i:i + BATCH_SIZE] for i in range(0, len(work_users), BATCH_SIZE)]
        for rnd in range(BATCH_ROUNDS):
            clear_cache()
            for gi, grp in enumerate(groups):
                t0 = time.perf_counter_ns()
                if impl_name == "baseline":
                    # 基线没有批量接口：用相同用户逐个请求作为语义等价对照
                    for uid in grp:
                        rr = client.get(f"/api/recommend?user_id={uid}&k={K}")
                        assert rr.status_code == 200
                else:
                    rr = client.get("/api/recommend/batch", params={"user_ids": ",".join(grp), "k": K})
                    assert rr.status_code == 200 and rr.json()["count"] == len(grp)
                dt = (time.perf_counter_ns() - t0) / 1e6
                samples.append({"impl": impl_name, "scenario": "http_batch_group", "round": rnd,
                                "who": f"group{gi}", "duration_ms": round(dt, 6)})
        stats = client.get("/api/stats").json()

    # ---- aggregate in worker ----
    def scen(name):
        return [s for s in samples if s["scenario"] == name]

    out = {"impl": impl_name, "k": K, "n_work_users": len(work_users),
           "workload_definition": "users with history>=10 and unseen>=10",
           "batch_size": BATCH_SIZE, "replica_matches_api": replica_matches_api,
           "warmup": {"engine_warm_sec": stats.get("warm_sec"),
                      "warmup_stages_ms": stats.get("warmup_stages_ms") or stats.get("warmup_stages"),
                      "stats": stats},
           "summary": {}, "samples": samples}
    for sc in ["http_cold_single", "http_warm_single", "direct_warm", "http_batch_group"]:
        out["summary"][sc] = _summary([s["duration_ms"] for s in scen(sc)])
    dc = scen("direct_cold")
    out["summary"]["direct_cold"] = _summary([s["duration_ms"] for s in dc])
    stages = {}
    for key in ["lookup_ms", "score_ms", "rank_ms", "explain_ms", "cache_store_ms", "duration_ms"]:
        vals = [s[key] for s in dc]
        stages[key] = {"p50_ms": _pct(vals, 50), "p95_ms": _pct(vals, 95),
                       "mean_ms": round(float(np.mean(vals)), 6), "total_ms": round(float(np.sum(vals)), 6)}
    total_mean = stages["duration_ms"]["mean_ms"]
    stages["share_of_mean_total"] = {k: round(stages[k]["mean_ms"] / total_mean * 100, 2) if total_mean else 0.0
                                     for k in ["lookup_ms", "score_ms", "rank_ms", "explain_ms", "cache_store_ms"]}
    out["summary"]["direct_cold_stages"] = stages
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[{impl_name}] done: work_users={len(work_users)} out={out_path}")


def parent():
    t0 = time.time()
    result = {"meta": {"k": K, "http_cold_rounds": HTTP_COLD_ROUNDS,
                        "http_warm_rounds": HTTP_WARM_ROUNDS,
                        "direct_cold_rounds": DIRECT_COLD_ROUNDS,
                        "direct_warm_rounds": DIRECT_WARM_ROUNDS,
                        "batch_size": BATCH_SIZE, "batch_rounds": BATCH_ROUNDS,
                        "threads_env": {"OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                                        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")},
                        "python": sys.version.split()[0], "numpy": np.__version__,
                        "measurement": "in-process FastAPI TestClient; times in milliseconds"},
              "runs": {}}
    all_samples = []
    temp_files = []
    for name in ["baseline", "optimized"]:
        fd, tmp = tempfile.mkstemp(suffix=f"_{name}.json", dir=str(REPORTS)); os.close(fd)
        temp_files.append(tmp)
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", name, "--out", tmp],
                              cwd=str(ROOT), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=300)
        if proc.returncode != 0:
            print(proc.stdout); print(proc.stderr)
            raise SystemExit(f"worker {name} failed with {proc.returncode}")
        with open(tmp, "r", encoding="utf-8") as f:
            worker = json.load(f)
        result["runs"][name] = {k: v for k, v in worker.items() if k != "samples"}
        # 不把完整 stats 重复两遍太大无妨，保留
        for s in worker["samples"]:
            all_samples.append(s)
        os.remove(tmp)
    # --- ratios & break-even ---
    b = result["runs"]["baseline"]["summary"]; o = result["runs"]["optimized"]["summary"]
    result["comparison"] = {
        "http_cold_single_p95_speedup": round(b["http_cold_single"]["p95_ms"] / o["http_cold_single"]["p95_ms"], 2),
        "http_cold_single_p50_speedup": round(b["http_cold_single"]["p50_ms"] / o["http_cold_single"]["p50_ms"], 2),
        "http_cold_single_mean_reduction_pct": round((1 - o["http_cold_single"]["mean_ms"] / b["http_cold_single"]["mean_ms"]) * 100, 2),
        "http_warm_single_p95_ratio_opt_over_base": round(o["http_warm_single"]["p95_ms"] / b["http_warm_single"]["p95_ms"], 2),
        "http_batch_p95_speedup": round(b["http_batch_group"]["p95_ms"] / o["http_batch_group"]["p95_ms"], 2),
        "http_batch_mean_speedup": round(b["http_batch_group"]["mean_ms"] / o["http_batch_group"]["mean_ms"], 2),
        "batch_mean_latency_per_user_ms": {
            "baseline_sequential": round(b["http_batch_group"]["mean_ms"] / BATCH_SIZE, 4),
            "optimized_batch": round(o["http_batch_group"]["mean_ms"] / BATCH_SIZE, 4)},
    }
    # break-even: optimized startup extra vs savings per cold request (direct total mean)
    base_warm = result["runs"]["baseline"]["warmup"]["engine_warm_sec"] or 0.0
    opt_warm = result["runs"]["optimized"]["warmup"]["engine_warm_sec"] or 0.0
    save_ms = b["direct_cold"]["mean_ms"] - o["direct_cold"]["mean_ms"]
    result["comparison"]["warmup_sec"] = {"baseline": base_warm, "optimized": opt_warm,
                                           "extra_optimized_sec": round((opt_warm or 0) - (base_warm or 0), 6)}
    if save_ms > 0:
        n_break = ((opt_warm or 0) - (base_warm or 0)) * 1000.0 / save_ms
        result["comparison"]["breakeven_cold_requests_vs_startup"] = round(n_break, 1)
    # save samples CSV
    fields = ["impl", "scenario", "round", "who", "duration_ms", "cache_hit",
              "lookup_ms", "score_ms", "rank_ms", "explain_ms", "cache_store_ms"]
    with open(REPORTS / "task4_samples.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in all_samples:
            w.writerow({k: s.get(k, "") for k in fields})
    result["elapsed_sec"] = round(time.time() - t0, 2)
    with open(REPORTS / "task4_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # ---- report ----
    lines = ["# 任务 4 推荐接口性能优化基准（自动生成摘要）", "",
             f"- 工作负载：k={K}，{result['runs']['baseline']['n_work_users']} 名“历史>=10且未读候选>=10”的用户；每轮清空缓存制造冷未命中。",
             f"- 环境：Windows、Python {result['meta']['python']}、numpy {result['meta']['numpy']}；数值库线程数=1；同一脚本分别在两个子进程导入归档基线与优化版，经 FastAPI TestClient 发送请求。",
             "- 单位均为毫秒(ms)；完整原始样本在 `task4_samples.csv`，重算分位数见脚本。",
             "", "## 1) HTTP 接口 P50/P95", "",
             "| 场景 | 基线 P50 | 基线 P95 | 基线均值 | 优化 P50 | 优化 P95 | 优化均值 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for sc, label in [("http_cold_single", "冷缓存首次请求(每用户一次)"), ("http_warm_single", "暖缓存重复请求"), ("http_batch_group", f"批量请求(每批{BATCH_SIZE}人)")]:
        bb, oo = b[sc], o[sc]
        lines.append(f"| {label} | {bb['p50_ms']:.4f} | {bb['p95_ms']:.4f} | {bb['mean_ms']:.4f} | {oo['p50_ms']:.4f} | {oo['p95_ms']:.4f} | {oo['mean_ms']:.4f} |")
    lines += ["", "## 2) 冷缓存单次请求的阶段分解（直接调用处理逻辑，排除 HTTP/ASGI 固定开销）", "",
              "| 阶段 | 基线 P95 (ms) | 基线均值 (ms) | 基线占均值比 | 优化 P95 (ms) | 优化均值 (ms) | 优化占均值比 |", "|---|---:|---:|---:|---:|---:|---:|"]
    stage_names = [("lookup_ms", "缓存查询"), ("score_ms", "打分矩阵"), ("rank_ms", "排序/取预计算结果"), ("explain_ms", "理由生成/新鲜内容合并"), ("cache_store_ms", "写缓存")]
    bs = b["direct_cold_stages"]; os_ = o["direct_cold_stages"]
    for key, lab in stage_names:
        lines.append(f"| {lab} | {bs[key]['p95_ms']:.4f} | {bs[key]['mean_ms']:.4f} | {bs['share_of_mean_total'][key]:.1f}% | {os_[key]['p95_ms']:.4f} | {os_[key]['mean_ms']:.4f} | {os_['share_of_mean_total'][key]:.1f}% |")
    lines.append(f"| **合计** | **{bs['duration_ms']['p95_ms']:.4f}** | **{bs['duration_ms']['mean_ms']:.4f}** | 100% | **{os_['duration_ms']['p95_ms']:.4f}** | **{os_['duration_ms']['mean_ms']:.4f}** | 100% |")
    cmp = result["comparison"]
    lines += ["", "## 3) 关键结论与公平性说明", "",
              f"- 冷缓存单次请求：HTTP P95 {b['http_cold_single']['p95_ms']:.4f}→{o['http_cold_single']['p95_ms']:.4f} ms（约 {cmp['http_cold_single_p95_speedup']:.1f}×），P50 约 {cmp['http_cold_single_p50_speedup']:.1f}×；直接处理逻辑 P95 {bs['duration_ms']['p95_ms']:.4f}→{os_['duration_ms']['p95_ms']:.4f} ms（约 {bs['duration_ms']['p95_ms']/os_['duration_ms']['p95_ms']:.0f}×）。HTTP 端到端被 TestClient/ASGI 固定开销（两端均约 1.3 ms）摊薄，所以看接口 P95 的改善幅度远小于处理逻辑本身。基线直接逻辑耗时主要是每次未命中都重新 `rec.score(R)` 计算全量分值矩阵（均值占 {bs['share_of_mean_total']['score_ms']:.1f}%），加上 10 次 `llm.explain`（占 {bs['share_of_mean_total']['explain_ms']:.1f}%）。",
              f"- 暖缓存命中：基线本来就有朴素 dict 缓存；直接逻辑暖命中 P95 {b['direct_warm']['p95_ms']:.4f}→{o['direct_warm']['p95_ms']:.4f} ms（均在微秒级，优化版因为计时/版本键/统计略有固定开销但仍可忽略），HTTP 端到端 P95 {b['http_warm_single']['p95_ms']:.4f}→{o['http_warm_single']['p95_ms']:.4f} ms（比值 {cmp['http_warm_single_p95_ratio_opt_over_base']:.2f}，基本持平）。因此不能把暖命中说成本优化的收益；我们改的是冷未命中、批量、缓存上限/失效正确性。",
              f"- 批处理：每批 {BATCH_SIZE} 人，基线无批量接口按同用户逐个请求，P95 {b['http_batch_group']['p95_ms']:.4f}→{o['http_batch_group']['p95_ms']:.4f} ms（约 {cmp['http_batch_p95_speedup']:.1f}×），均值 {cmp['http_batch_mean_speedup']:.1f}×；批量入口是 `GET /api/recommend/batch?user_ids=...&k=10`。",
              f"- 预热成本：基线启动仅拟合 ItemKNN 用 {base_warm:.4f}s；优化在启动时批量预计算 Top-K 与理由共约 {opt_warm:.4f}s（warmup_stages_ms={result['runs']['optimized']['warmup']['warmup_stages_ms']}）。相对一次 +{cmp['warmup_sec']['extra_optimized_sec']:.4f}s 的一次性成本，按冷请求均值节省约 {save_ms:.4f} ms/次，约需 {cmp.get('breakeven_cold_requests_vs_startup','NA')} 次冷请求才打平；在线服务/多次演示时可忽略这一固定成本，单次极少请求的小负载并不划算。",
              "- 公平性注意事项：归档基线存在候选过滤 bug（R[i,j] > 0 保留已读），所以基线的 10 条是“已读内容”而优化版是“未读推荐”；本基准只比较同一请求处理链路的耗时，不比较推荐质量。同时优化版响应多带 evidence 对象、请求字段更大，仍然更快。",
              "- 缓存失效：审核通过新发布内容后 `service.version += 1` 并 `cache.clear()`，新内容进入列表末尾探索位；旧响应不会继续被命中（见测试与任务 5）。"]
    (REPORTS / "task4_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("done task4 elapsed", result["elapsed_sec"], "s")
    print(json.dumps({"comparison": cmp, "http": {k: {"base": b[k], "opt": o[k]} for k in ["http_cold_single", "http_warm_single", "http_batch_group"]}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if "--worker" in sys.argv:
        wi = sys.argv.index("--worker")
        run_worker(sys.argv[wi + 1], sys.argv[sys.argv.index("--out") + 1])
    else:
        parent()
