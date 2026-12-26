"""API 边界/异常参数回归：发布长度、批量上限、查询参数与错误 JSON。"""


def test_publish_length_and_login_validation_edges(client):
    assert client.post("/api/publish", json={"text": "   "}).status_code == 400
    assert client.post("/api/publish", json={"text": "短"}).status_code == 400
    assert client.post("/api/publish", json={"text": "x" * 1001, "user_id": "u0020"}).status_code == 400
    assert client.post("/api/publish", json={"user_id": "u0020"}).status_code == 400
    assert client.post("/api/publish", json={"text": "正常内容测试", "user_id": "u9999"}).status_code == 404
    # 长度恰为 4 的正常文本可以通过（p0001 仅在内存中创建，fixture 每次重置）
    ok = client.post("/api/publish", json={"text": "测试内容", "user_id": "u0020"})
    assert ok.status_code == 200 and ok.json()["published"] is True
    assert client.post("/api/login", json={}).status_code == 404
    assert client.post("/api/login", json={"user_id": "u9999"}).status_code == 404


def test_query_limits_and_unknown_route_edges(client):
    assert client.get("/api/recommend/batch?user_ids=u0020&k=51").status_code == 422
    assert client.get("/api/recommend/batch?user_ids=" + ",".join(["u0020"] * 201)).status_code == 400
    assert client.post("/api/recommend/batch", json={"user_ids": ["u0020"] * 201}).status_code == 422
    assert client.get("/api/audit?limit=0").status_code == 422
    assert client.get("/api/audit?limit=201").status_code == 422
    assert client.get("/api/recommend?user_id=u0020&k=-1").status_code == 422
    nf = client.get("/api/does-not-exist")
    assert nf.status_code == 404 and nf.json().get("detail") == "Not Found"
    # 非法 JSON 请求体由 FastAPI 返回 422
    bad = client.post("/api/publish", content=b"{not-json", headers={"Content-Type": "application/json"})
    assert bad.status_code == 422
