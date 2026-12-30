"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  -> http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈

相对基线的关键改动
------------------
* /api/recommend 候选过滤由 `R[i,j] > 0`（保留已读）修正为 `== 0`（只推未读）。
* 推荐理由由真实 ItemKNN 贡献邻居/热度回退生成，附 evidence 字段。
* 推荐改用 RecommendationService 批量预计算 + 响应缓存；新增 /api/recommend/batch。
* 审核结果带原文偏移 evidence_start/evidence_end, 重试与降级字段来自 llm_client。
* 审核通过的用户发布内容真正进入推荐池（末尾探索位）并使缓存失效。
"""
import csv
import io
import json
import os
import sys
import threading
import time
import uuid

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
from recommend_service import RecommendationService  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {"service": None, "llm": llm_client.LLMClient(), "audit": [], "warm_sec": None}
_AUDIT_LOCK = threading.RLock()


@app.middleware("http")
async def add_basic_security_headers(request, call_next):
    """给所有响应加安全头与请求关联 ID（页面仍需内联脚本，暂未启用严格 CSP）。"""
    incoming = request.headers.get("x-request-id", "").strip()
    safe = incoming and len(incoming) <= 64 and all(c.isalnum() or c in "-_." for c in incoming)
    request_id = incoming if safe else uuid.uuid4().hex
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    return response


class BatchRecommendRequest(BaseModel):
    user_ids: list[str] = Field(..., min_length=1, max_length=200,
                                description="用户编号列表，最多 200 个")
    k: int = Field(10, ge=1, le=50)


def _ensure_service():
    if ENGINE["service"] is None:
        t0 = time.perf_counter()
        ENGINE["service"] = RecommendationService(R, DATA["users"], DATA["items"])
        ENGINE["warm_sec"] = round(time.perf_counter() - t0, 6)
    return ENGINE["service"]


@app.on_event("startup")
def _warm():
    _ensure_service()


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    uid = body.get("user_id", "")
    if uid not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先审核；只有 normal 才真正进入推荐池，并使缓存失效。"""
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    if len(text) > 1000:
        raise HTTPException(400, "text too long (max 1000 chars)")
    owner = body.get("user_id") or "anonymous"
    if owner != "anonymous" and owner not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    res = ENGINE["llm"].moderate(text)
    svc = _ensure_service()
    with _AUDIT_LOCK:
        audit_id = f"a{len(ENGINE['audit']) + 1:05d}"
        record = {"audit_id": audit_id, "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "user_id": owner, "text": text, **res}
        item = None
        if res["label"] == "normal":
            item = svc.add_published(text, owner_id=owner, audit_id=audit_id)
            record["item_id"] = item["item_id"]
        ENGINE["audit"].append(record)
        if len(ENGINE["audit"]) > 500:
            ENGINE["audit"] = ENGINE["audit"][-500:]
    return {"audit": res, "published": res["label"] == "normal",
            "item_id": item["item_id"] if item else None, "item": item}


@app.get("/api/recommend")
def recommend(user_id: str, k: int = Query(10, ge=1, le=50)):
    """给指定用户返回 Top-K(只含未交互候选)，附可核验理由与缓存元信息。"""
    svc = _ensure_service()
    if user_id not in svc.user_index:
        raise HTTPException(404, "user not found")
    items, tm = svc.recommend(user_id, k)
    resp = JSONResponse(items)
    resp.headers["X-Cache"] = "HIT" if tm["cache_hit"] else "MISS"
    resp.headers["Server-Timing"] = (f"lookup;dur={tm['lookup_ms']:.6f}, "
                                     f"rank;dur={tm['rank_ms']:.6f}, "
                                     f"explain;dur={tm['explain_ms']:.6f}, "
                                     f"total;dur={tm['total_ms']:.6f}")
    return resp


def _batch_response(svc, ids, k):
    if not ids:
        raise HTTPException(400, "user_ids is empty")
    if len(ids) > 200:
        raise HTTPException(400, "too many users in one batch (max 200)")
    missing = [uid for uid in ids if uid not in svc.user_index]
    if missing:
        raise HTTPException(404, f"user not found: {missing[:5]}")
    results, tm = svc.recommend_batch(ids, k)
    return {"count": len(results), "k": k, "results": results,
            "timing": {k2: v for k2, v in tm.items() if k2 != "items"}}


@app.get("/api/recommend/batch")
def recommend_batch(user_ids: str = Query(..., description="逗号分隔的用户编号，如 u0001,u0002"),
                    k: int = Query(10, ge=1, le=50)):
    """批量推荐接口（GET）：一次请求返回多个用户的 Top-K。"""
    svc = _ensure_service()
    ids = [x.strip() for x in user_ids.split(",") if x.strip()]
    return _batch_response(svc, ids, k)


@app.post("/api/recommend/batch")
def recommend_batch_post(body: BatchRecommendRequest):
    """批量推荐接口（JSON POST）：body 为 {"user_ids": [...], "k": 10}。"""
    svc = _ensure_service()
    ids = [str(x).strip() for x in body.user_ids if str(x).strip()]
    return _batch_response(svc, ids, body.k)


def _filtered_audit(label, source):
    with _AUDIT_LOCK:
        records = list(ENGINE["audit"])
    if label is not None:
        normalized = label.strip().lower()
        if normalized not in llm_client.VALID_LABELS:
            raise HTTPException(400, f"invalid label: {label!r}; expected one of {llm_client.VALID_LABELS}")
        records = [r for r in records if r.get("label") == normalized]
    if source:
        wanted = source.strip().lower()
        records = [r for r in records if str(r.get("source", "")).lower() == wanted]
    return records


@app.get("/api/audit")
def audit(limit: int = Query(20, ge=1, le=200),
          label: str | None = Query(None, description="只看某一审核标签：normal/ad/abuse/privacy"),
          source: str | None = Query(None, description="只看某一来源，如 mock/deepseek/offline_fallback")):
    """返回最近审核记录；可按 label（大小写不敏感）与 source 过滤后再取最近 limit 条。"""
    records = _filtered_audit(label, source)
    return records[-limit:]


@app.get("/api/audit/export")
def audit_export(format: str = Query("jsonl", pattern="^(jsonl|csv)$"),
                 label: str | None = Query(None), source: str | None = Query(None)):
    """导出审核记录（当前内存中的全部匹配记录，不受 audit 默认 limit 限制）；支持 jsonl/csv。"""
    records = _filtered_audit(label, source)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    if format == "jsonl":
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        return Response(content=body, media_type="application/x-ndjson; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="audit_export_{stamp}.jsonl"'})
    fields = ["audit_id", "created_at", "user_id", "label", "confidence", "evidence",
              "evidence_start", "evidence_end", "evidence_kind", "source", "degraded",
              "attempts", "item_id", "text"]
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    for r in records:
        w.writerow({f: r.get(f, "") for f in fields})
    return Response(content="\ufeff" + buf.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="audit_export_{stamp}.csv"'})


@app.get("/api/stats")
def stats():
    svc = _ensure_service()
    st = svc.stats()
    with _AUDIT_LOCK:
        audit_rows = list(ENGINE["audit"])
    n_audit = len(audit_rows)
    label_counts = {lab: sum(1 for r in audit_rows if r.get("label") == lab)
                    for lab in llm_client.VALID_LABELS}
    source_counts = {}
    for r in audit_rows:
        src = str(r.get("source", "unknown"))
        source_counts[src] = source_counts.get(src, 0) + 1
    return {"users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"), "cache_size": st["cache"]["size"],
            "cache": st["cache"], "warmup_stages_ms": st["warmup_stages_ms"],
            "service_version": st["version"], "fresh_count": st["fresh_count"],
            "precomputed_recommendations": st["precomputed_recommendations"],
            "audit_count": n_audit, "audit_label_counts": label_counts,
            "audit_source_counts": source_counts}


@app.get("/api/health")
def health():
    """轻量健康检查：确认数据已加载、推荐索引已预热、当前 LLM 后端可见。"""
    svc = _ensure_service()
    st = svc.stats()
    return {"status": "ok", "service": "campus-rec-moderation", "service_ready": True,
            "users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"), "cache_size": st["cache"]["size"],
            "fresh_count": st["fresh_count"], "version": st["version"]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
