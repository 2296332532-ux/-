"""新增：审核记录按标签/来源筛选的回归测试。"""


def _publish(client, text):
    r = client.post("/api/publish", json={"text": text, "user_id": "u0020"})
    assert r.status_code == 200
    return r.json()


def test_audit_filter_by_label_source_and_limit(client):
    _publish(client, "低价出售考试答案，需要的私聊加微信")     # ad，被拦截
    _publish(client, "今晚七点图书馆三楼自习，有人一起吗？")   # normal，已发布
    _publish(client, "图书馆三楼自习都不会，你脑子有问题吧")   # abuse，被拦截
    all_rows = client.get("/api/audit?limit=10").json()
    assert [r["label"] for r in all_rows] == ["ad", "normal", "abuse"]
    assert all(r["source"] == "mock" for r in all_rows)
    ads = client.get("/api/audit?label=ad").json()
    assert len(ads) == 1 and ads[0]["label"] == "ad" and ads[0]["text"].startswith("低价出售")
    normal = client.get("/api/audit?label=NORMAL&source=MOCK").json()
    assert len(normal) == 1 and normal[0]["label"] == "normal" and normal[0]["item_id"] == "p0001"
    assert client.get("/api/audit?source=deepseek").json() == []
    assert [r["label"] for r in client.get("/api/audit?source=mock&limit=1").json()] == ["abuse"]
    assert client.get("/api/audit?label=spam").status_code == 400
    # 过滤不改变 audit 总数/原顺序
    assert client.get("/api/stats").json()["audit_count"] == 3


def test_stats_reports_audit_counts_by_label_and_source(client):
    s0 = client.get("/api/stats").json()
    assert s0["audit_count"] == 0
    assert s0["audit_label_counts"] == {"normal": 0, "ad": 0, "abuse": 0, "privacy": 0}
    assert s0["audit_source_counts"] == {}
    _publish(client, "低价出售考试答案，需要的私聊加微信")
    _publish(client, "今晚七点图书馆三楼自习，有人一起吗？")
    _publish(client, "图书馆三楼自习都不会，你脑子有问题吧")
    s1 = client.get("/api/stats").json()
    assert s1["audit_count"] == 3
    assert s1["audit_label_counts"] == {"normal": 1, "ad": 1, "abuse": 1, "privacy": 0}
    assert s1["audit_source_counts"] == {"mock": 3}
