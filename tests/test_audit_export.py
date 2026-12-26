"""审核记录导出（JSONL/CSV）回归测试。"""
import csv
import io
import json


def test_audit_export_jsonl_csv_and_filters(client):
    for text in ["低价出售考试答案，需要的私聊加微信", "今晚七点图书馆三楼自习，有人一起吗？", "图书馆三楼自习都不会，你脑子有问题吧"]:
        assert client.post("/api/publish", json={"text": text, "user_id": "u0020"}).status_code == 200
    r = client.get("/api/audit/export?format=jsonl&label=ad")
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/x-ndjson")
    assert ".jsonl" in r.headers["content-disposition"]
    rows = [json.loads(line) for line in r.text.splitlines() if line.strip()]
    assert len(rows) == 1 and rows[0]["label"] == "ad" and rows[0]["source"] == "mock"
    r = client.get("/api/audit/export?format=csv")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert ".csv" in r.headers["content-disposition"]
    text = r.content.decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    assert [x["label"] for x in rows] == ["ad", "normal", "abuse"]
    assert rows[1]["item_id"] == "p0001" and "今晚七点" in rows[1]["text"]
    rows = list(csv.DictReader(io.StringIO(client.get("/api/audit/export?format=csv&label=normal&source=mock").content.decode("utf-8-sig"))))
    assert len(rows) == 1 and rows[0]["label"] == "normal"
    assert client.get("/api/audit/export?format=xml").status_code == 422
    assert client.get("/api/audit/export?format=jsonl&label=spam").status_code == 400
