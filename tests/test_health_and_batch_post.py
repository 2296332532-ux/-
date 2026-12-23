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
