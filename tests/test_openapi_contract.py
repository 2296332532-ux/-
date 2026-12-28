"""OpenAPI 合约测试：已实现路由/方法、请求体 schema、交互文档可达。"""


def test_openapi_exposes_all_implemented_routes_and_methods(client):
    r = client.get("/openapi.json")
    assert r.status_code == 200
    spec = r.json()
    assert spec["info"]["title"] == "Campus Rec & Moderation"
    paths = spec["paths"]
    expected = {
        "/": {"get"}, "/api/login": {"post"}, "/api/publish": {"post"},
        "/api/recommend": {"get"}, "/api/recommend/batch": {"get", "post"},
        "/api/audit": {"get"}, "/api/audit/export": {"get"},
        "/api/stats": {"get"}, "/api/health": {"get"},
    }
    for path, methods in expected.items():
        assert path in paths, path
        assert methods.issubset(set(paths[path])), (path, set(paths[path]))
    assert client.get("/docs").status_code == 200


def test_openapi_batch_schema_and_query_bounds(client):
    spec = client.get("/openapi.json").json()
    schemas = spec["components"]["schemas"]
    assert "BatchRecommendRequest" in schemas
    body = schemas["BatchRecommendRequest"]
    assert set(body["required"]) == {"user_ids"} and "k" in body["properties"]
    assert body["properties"]["user_ids"].get("maxItems") == 200
    params = {p["name"]: p for p in spec["paths"]["/api/recommend"]["get"]["parameters"]}
    assert params["k"]["schema"]["maximum"] == 50 and params["k"]["schema"]["minimum"] == 1
    export_params = {p["name"]: p for p in spec["paths"]["/api/audit/export"]["get"]["parameters"]}
    assert export_params["format"]["schema"]["default"] == "jsonl"
