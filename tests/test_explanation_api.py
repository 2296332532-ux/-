"""任务 4/5：FastAPI 接口行为、候选过滤、可核验解释、缓存失效、发布入池。"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))


def test_stats_and_login(client):
    s = client.get("/api/stats")
    assert s.status_code == 200
    st = s.json()
    assert st["users"] == 320 and st["items"] == 60 and st["interactions"] == 5290
    assert st["llm_backend"] == "mock" and st["llm_model"] == "rule-mock-v1"
    assert st["precomputed_recommendations"] > 0
    r = client.post("/api/login", json={"user_id": "u0020"})
    assert r.status_code == 200 and r.json()["user_id"] == "u0020"
    assert client.post("/api/login", json={"user_id": "nope"}).status_code == 404


def test_recommend_only_unseen_and_reason_is_traceable(client):
    import main as m
    uid = "u0020"
    i = m.ENGINE["service"].user_index[uid]
    seen = set(int(j) for j in np.flatnonzero(m.R[i] > 0))
    r = client.get(f"/api/recommend?user_id={uid}&k=10")
    assert r.status_code == 200
    assert r.headers.get("x-cache") == "MISS"
    assert "total;dur=" in r.headers.get("server-timing", "")
    items = r.json()
    assert len(items) == 10
    assert len({x["item_id"] for x in items}) == 10
    S_eff = m.ENGINE["service"].S_eff
    for x in items:
        j = int(x["item_id"][1:]) - 1
        assert j not in seen, "修复后的推荐绝不能包含已交互内容"
        assert x["reason"].strip()
        ev = x["evidence"]
        assert ev["type"] == "itemknn_neighbors" and ev["item_id"] == x["item_id"]
        assert ev["user_history_size"] == len(seen)
        assert len(ev["neighbors"]) >= 1
        for nb in ev["neighbors"]:
            l = int(nb["item_id"][1:]) - 1
            assert l in seen, "理由里的邻居必须确实是该用户互动过的内容"
            assert nb["similarity"] > 0
            assert abs(nb["similarity"] - round(float(S_eff[l, j]), 4)) < 1e-9
        top = ev["neighbors"][0]
        assert f"《{top['title']}》" in x["reason"]
        assert f"{top['similarity']:.4f}" in x["reason"]
        assert abs(x["score"] - round(float((m.R @ S_eff)[i, j]), 4)) < 1e-9
    # 第二次同请求必须命中缓存且内容一致
    r2 = client.get(f"/api/recommend?user_id={uid}&k=10")
    assert r2.status_code == 200 and r2.headers.get("x-cache") == "HIT"
    assert r2.json() == items


def test_zero_history_uses_honest_popularity_fallback_and_full_history_returns_empty(client):
    import main as m
    r = client.get("/api/recommend?user_id=u0320&k=3")
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 3
    for x in data:
        assert x["evidence"]["type"] == "popularity_fallback"
        j = int(x["item_id"][1:]) - 1
        assert x["evidence"]["interaction_count"] == int(m.R[:, j].sum())
        assert "全站热度" in x["reason"]
        assert x["rank_source"] == "popularity_fallback"
    # u0001 已与全部 60 条交互：修复过滤后返回空列表，而不是把读完的内容再推一遍
    r2 = client.get("/api/recommend?user_id=u0001&k=5")
    assert r2.status_code == 200 and r2.json() == []


def test_recommendation_results_always_carry_rank_source(client):
    seen = client.get("/api/recommend?user_id=u0020&k=5").json()
    assert len(seen) == 5 and all(x["rank_source"] == "itemknn_neighbors" for x in seen)
    cached = client.get("/api/recommend?user_id=u0020&k=5")
    assert cached.headers.get("x-cache") == "HIT"
    assert all(x["rank_source"] == "itemknn_neighbors" for x in cached.json())


def test_invalid_params_and_batch(client):
    assert client.get("/api/recommend?user_id=u9999&k=5").status_code == 404
    assert client.get("/api/recommend?user_id=u0020&k=0").status_code == 422
    assert client.get("/api/recommend?user_id=u0020&k=51").status_code == 422
    rr = client.get("/api/recommend/batch?user_ids=u0020,u0021,u0022&k=5")
    assert rr.status_code == 200
    body = rr.json()
    assert body["count"] == 3 and len(body["results"]) == 3
    assert body["timing"]["n_users"] == 3
    for row in body["results"]:
        assert len(row["items"]) == 5
        assert all(it["evidence"]["type"] in ("itemknn_neighbors", "popularity_fallback") for it in row["items"])
    single = client.get("/api/recommend?user_id=u0020&k=5").json()
    assert body["results"][0]["items"] == single
    assert client.get("/api/recommend/batch?user_ids=u0020,nope&k=5").status_code == 404
    assert client.get("/api/recommend/batch?user_ids=%20,%20&k=5").status_code == 400


def test_publish_moderates_then_enters_pool_and_invalidates_cache(client):
    uid = "u0020"
    first = client.get(f"/api/recommend?user_id={uid}&k=10")
    assert first.headers.get("x-cache") == "MISS"
    assert client.get(f"/api/recommend?user_id={uid}&k=10").headers.get("x-cache") == "HIT"

    # 广告内容被拦截，不进入推荐池
    ad_text = "低价出售考试答案，需要的私聊加微信"
    ra = client.post("/api/publish", json={"text": ad_text, "user_id": uid})
    assert ra.status_code == 200
    ba = ra.json()
    assert ba["published"] is False and ba["item_id"] is None
    a = ba["audit"]
    assert a["label"] == "ad" and a["degraded"] is False
    assert ad_text[a["evidence_start"]:a["evidence_end"]] == a["evidence"] and a["evidence"]

    # 正常内容通过审核 -> 真正进入推荐池末尾探索位 -> 缓存失效
    good_text = "今晚七点图书馆三楼自习，有人一起吗？"
    rn = client.post("/api/publish", json={"text": good_text, "user_id": uid})
    assert rn.status_code == 200
    bn = rn.json()
    assert bn["published"] is True and bn["item_id"] == "p0001"
    assert bn["audit"]["label"] == "normal"
    assert good_text[bn["audit"]["evidence_start"]:bn["audit"]["evidence_end"]] == bn["audit"]["evidence"] == good_text

    after = client.get(f"/api/recommend?user_id={uid}&k=10")
    assert after.status_code == 200 and after.headers.get("x-cache") == "MISS", "发布后旧缓存应失效"
    items = after.json()
    assert len(items) == 10
    last = items[-1]
    assert last["item_id"] == "p0001" and last["rank_source"] == "fresh_exploration"
    assert last["evidence"]["type"] == "fresh_published"
    assert last["evidence"]["owner_id"] == uid and last["evidence"]["audit_id"] == "a00002"
    # 新内容对所有用户可见；再次请求走新版本缓存
    other = client.get("/api/recommend?user_id=u0021&k=10").json()
    assert any(x["item_id"] == "p0001" for x in other)
    again = client.get(f"/api/recommend?user_id={uid}&k=10")
    assert again.headers.get("x-cache") == "HIT" and again.json()[-1]["item_id"] == "p0001"

    audits = client.get("/api/audit?limit=10").json()
    assert len(audits) == 2
    assert [x["label"] for x in audits] == ["ad", "normal"]
    assert audits[0].get("item_id") is None and audits[1]["item_id"] == "p0001"
    assert audits[0]["evidence_start"] == 0

    # 参数/输入异常
    assert client.post("/api/publish", json={"text": "abc"}).status_code == 400
    assert client.post("/api/publish", json={"text": "正常内容测试一下", "user_id": "nope"}).status_code == 404
    st = client.get("/api/stats").json()
    assert st["service_version"] == 1 and st["fresh_count"] == 1 and st["audit_count"] == 2


def test_html_exposes_evidence_highlight_and_escaping(client):
    r = client.get("/")
    assert r.status_code == 200
    html = r.text
    assert "const esc=" in html and "evid" in html and "highlight(" in html
    assert "esc(x.reason)" in html and "esc(x.title)" in html
    assert "text.slice(start,end)===evidence" in html and "<mark>" in html
    assert 'value="u0020"' in html
