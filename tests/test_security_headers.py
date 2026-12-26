"""安全响应头回归测试。"""


def test_basic_security_headers_on_html_api_and_not_found(client):
    for path in ["/", "/api/health", "/api/recommend?user_id=u0020&k=2", "/static/index.html"]:
        r = client.get(path)
        assert r.status_code == 200, path
        assert r.headers.get("x-content-type-options") == "nosniff"
        assert r.headers.get("x-frame-options") == "DENY"
        assert r.headers.get("referrer-policy") == "no-referrer"
        assert "camera=()" in r.headers.get("permissions-policy", "")
    assert client.get("/api/nope").headers.get("x-content-type-options") == "nosniff"
