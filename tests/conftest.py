import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in [ROOT / "ml", ROOT / "app"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


@pytest.fixture()
def client():
    """每个 API 测试用干净的内存服务（重读固定数据，重置缓存/审核记录）。"""
    import main as app_main
    import llm_client as LC
    from fastapi.testclient import TestClient
    app_main.ENGINE["service"] = None
    app_main.ENGINE["audit"].clear()
    app_main.ENGINE["llm"] = LC.LLMClient(backend="mock")
    app_main.ENGINE["warm_sec"] = None
    with TestClient(app_main.app) as c:
        yield c
