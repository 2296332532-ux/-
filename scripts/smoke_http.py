"""真实本地 HTTP 冒烟：启动 Uvicorn 临时端口，用 urllib 走一遍页面/健康检查/推荐/批量/发布。

运行: python scripts/smoke_http.py
输出: reports/http_smoke.json（不调用真实外部 LLM，默认 mock 后台）
"""
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in [ROOT / "ml", ROOT / "app"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import uvicorn  # noqa: E402
import main as app_main  # noqa: E402

REPORTS = ROOT / "reports"


def free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def http(method, url, body=None, timeout=15):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data is not None else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read().decode("utf-8")


def main():
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(uvicorn.Config(app_main.app, host="127.0.0.1", port=port,
                                          log_level="warning", access_log=False))
    th = threading.Thread(target=server.run, daemon=True)
    t0 = time.time()
    th.start()
    checks = []
    try:
        ready = False
        for _ in range(100):
            try:
                code, _, _ = http("GET", base + "/api/health", timeout=1)
                if code == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.1)
        checks.append({"check": "server_ready", "passed": ready})
        if not ready:
            raise RuntimeError("uvicorn did not start")

        code, _, text = http("GET", base + "/")
        checks.append({"check": "index_ok", "passed": code == 200 and "校园社群推荐与审核平台" in text and "const esc=" in text})

        code, _, text = http("GET", base + "/api/health")
        h = json.loads(text)
        checks.append({"check": "health_ok", "passed": code == 200 and h["status"] == "ok" and h["service_ready"] is True
                       and h["llm_backend"] == "mock"})

        code, headers, text = http("GET", base + "/api/recommend?user_id=u0020&k=5")
        items1 = json.loads(text)
        checks.append({"check": "recommend_first_miss", "passed": code == 200 and len(items1) == 5 and headers.get("x-cache") == "MISS"
                       and all(x["evidence"]["type"] == "itemknn_neighbors" for x in items1)})
        code, headers, _ = http("GET", base + "/api/recommend?user_id=u0020&k=5")
        checks.append({"check": "recommend_second_hit", "passed": code == 200 and headers.get("x-cache") == "HIT"})

        code, _, text = http("GET", base + "/api/recommend/batch?user_ids=u0020,u0021,u0022&k=5")
        bget = json.loads(text)
        checks.append({"check": "batch_get_ok", "passed": code == 200 and bget["count"] == 3})
        code, _, text = http("POST", base + "/api/recommend/batch", {"user_ids": ["u0020", "u0021"], "k": 3})
        bpost = json.loads(text)
        checks.append({"check": "batch_post_ok", "passed": code == 200 and bpost["count"] == 2})

        good = "今晚七点图书馆三楼自习，有人一起吗？"
        code, _, text = http("POST", base + "/api/publish", {"text": good, "user_id": "u0020"})
        pub = json.loads(text)
        checks.append({"check": "publish_normal_enters_pool", "passed": code == 200 and pub["published"] is True
                       and pub["audit"]["label"] == "normal" and pub["item_id"] == "p0001"})
        code, headers, text = http("GET", base + "/api/recommend?user_id=u0020&k=5")
        after = json.loads(text)
        checks.append({"check": "new_item_visible_after_publish_cache_invalidated",
                       "passed": code == 200 and headers.get("x-cache") == "MISS" and after[-1]["item_id"] == "p0001"
                       and after[-1]["rank_source"] == "fresh_exploration"})
        code, _, text = http("GET", base + "/api/audit?label=normal")
        audit = json.loads(text)
        checks.append({"check": "audit_label_filter", "passed": code == 200 and len(audit) == 1 and audit[0]["label"] == "normal"})
        code, _, text = http("POST", base + "/api/publish", {"text": "低价出售考试答案，加微信私聊", "user_id": "u0020"})
        adm = json.loads(text)
        checks.append({"check": "publish_ad_blocked", "passed": code == 200 and adm["published"] is False and adm["audit"]["label"] == "ad"})
        code, _, text = http("GET", base + "/api/stats")
        stats = json.loads(text)
        checks.append({"check": "stats_cache_effective", "passed": code == 200 and stats["cache"]["hits"] >= 1
                       and stats["fresh_count"] == 1 and stats["audit_count"] == 2})
    finally:
        server.should_exit = True
        th.join(timeout=10)
    out = {"all_passed": all(c["passed"] for c in checks), "n_checks": len(checks),
           "elapsed_sec": round(time.time() - t0, 3), "base_url": base, "checks": checks,
           "note": "Real local TCP HTTP via Uvicorn with the in-memory mock LLM; no external API calls."}
    (REPORTS / "http_smoke.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if not out["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
