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


def test_request_id_generated_sanitized_and_propagated(client):
    rid = client.get("/api/health").headers.get("x-request-id")
    assert rid and len(rid) >= 16 and all(c.isalnum() for c in rid)
    same = client.get("/api/health", headers={"X-Request-ID": "trace-abc_123.xy"})
    assert same.headers.get("x-request-id") == "trace-abc_123.xy"
    replaced = client.get("/api/health", headers={"X-Request-ID": "bad id<script>"})
    assert replaced.headers.get("x-request-id") != "bad id<script>"
    assert replaced.headers.get("x-request-id") and all(c.isalnum() for c in replaced.headers["x-request-id"])
    assert client.get("/api/nope").headers.get("x-request-id")
