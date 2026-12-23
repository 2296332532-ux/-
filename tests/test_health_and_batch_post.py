"""新增的运维健康检查与 JSON POST 批量接口回归测试。"""


def test_health_endpoint_reports_ready(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["service"] == "campus-rec-moderation"
    assert body["service_ready"] is True
    assert body["users"] == 320 and body["items"] == 60 and body["interactions"] == 5290
    assert body["llm_backend"] == "mock" and body["llm_model"] == "rule-mock-v1"
    assert body["cache_size"] == 0 and body["fresh_count"] == 0 and body["version"] == 0
    assert isinstance(body["warm_sec"], (int, float))


def test_batch_post_json_matches_get_and_validates(client):
    body = {"user_ids": ["u0020", "u0021", "u0022"], "k": 5}
    rp = client.post("/api/recommend/batch", json=body)
    assert rp.status_code == 200
    bp = rp.json()
    assert bp["count"] == 3 and bp["k"] == 5 and len(bp["results"]) == 3
    assert bp["timing"]["n_users"] == 3
    rg = client.get("/api/recommend/batch?user_ids=u0020,u0021,u0022&k=5")
    assert rg.status_code == 200
    assert bp["results"] == rg.json()["results"]
    assert client.post("/api/recommend/batch", json={"user_ids": []}).status_code == 422
    assert client.post("/api/recommend/batch", json={"user_ids": ["u0020"], "k": 0}).status_code == 422
    assert client.post("/api/recommend/batch", json={"user_ids": ["u0020", "nope"]}).status_code == 404
    assert client.post("/api/recommend/batch", json={"user_ids": ["   "] * 2}).status_code == 400
