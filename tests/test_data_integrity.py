"""数据完整性测试：核对审计报告、固定种子可复现性以及生成器的已知口径。"""
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
FILES = ["users.csv", "items.csv", "interactions.csv", "texts.csv", "social.csv", "context.csv"]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _csv(name):
    with open(DATA / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_dataset_shapes_hashes_and_audit_are_consistent():
    audit = json.loads((REPORTS / "data_audit.json").read_text(encoding="utf-8"))
    sizes = {name: len(_csv(name)) for name in FILES}
    assert sizes == {"users.csv": 320, "items.csv": 60, "interactions.csv": 5290,
                     "texts.csv": 900, "social.csv": 971, "context.csv": 5290}
    assert audit["sizes"] == {"users": 320, "items": 60, "interactions": 5290, "texts": 900,
                              "social_edges": 971, "context_rows": 5290, "R_nonzero": 5290,
                              "R_density": round(5290 / (320 * 60), 6)}
    for name in FILES:
        assert audit["files"][name]["sha256"] == _sha(DATA / name)
        assert audit["files"][name]["bytes"] == (DATA / name).stat().st_size


def test_gen_data_default_seed_reproduces_exact_csv_bytes(tmp_path):
    out = tmp_path / "regen"
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_data.py"), "--out", str(out)],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    for name in FILES:
        assert _sha(out / name) == _sha(DATA / name), name


def test_label_distribution_noise_flags_and_context_quirk():
    inter = _csv("interactions.csv")
    texts = _csv("texts.csv")
    ctx = _csv("context.csv")
    assert Counter(t["label"] for t in texts) == {"normal": 400, "ad": 190, "abuse": 170, "privacy": 140}
    assert Counter(t["label_source"] for t in texts) == {"groupA": 824, "groupB": 76}
    assert Counter(r["is_noise"] for r in inter) == {"0": 5026, "1": 264}
    assert Counter(r["action"] for r in inter) == {"click": 3987, "collect": 1303}
    assert len(ctx) == len(inter) == 5290
    # 已知生成口径：列名叫 is_weekend，实际生成规则是 hour >= 18（晚间），保留原数据并测试记录
    assert all(int(c["is_weekend"]) == int(int(c["hour"]) >= 18) for c in ctx)
    assert all(c["user_id"] == i["user_id"] and c["item_id"] == i["item_id"] for c, i in zip(ctx, inter))
