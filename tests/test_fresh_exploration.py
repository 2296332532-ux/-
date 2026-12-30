"""已审核新发布内容的探索位规则：小 k 至少 1 位、k//10 上限、顺序、最多保留 20 条。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in [ROOT / "ml", ROOT / "app"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import data as D  # noqa: E402
from recommend_service import RecommendationService  # noqa: E402


def _service():
    d = D.load_all(str(ROOT / "data"))
    return RecommendationService(D.build_matrix(d["inter"], len(d["users"]), len(d["items"])), d["users"], d["items"])


def test_fresh_slots_use_latest_first_and_at_least_one_for_small_k():
    svc = _service()
    base5 = [x["item_id"] for x in svc.precomputed[svc.user_index["u0020"]][:20]]
    for idx in range(1, 4):
        svc.add_published(f"审核通过的新内容{idx}", owner_id="u0020", audit_id=f"a{idx}")
    # k=1: max(1, k//10)=1 个探索位，原 Top1 被替换
    r1, _ = svc.recommend("u0020", 1)
    assert [x["item_id"] for x in r1] == ["p0003"]
    assert r1[0]["rank_source"] == "fresh_exploration"
    # k=5: 1 个探索位；base[:4] + latest fresh
    r5, _ = svc.recommend("u0020", 5)
    assert [x["item_id"] for x in r5] == base5[:4] + ["p0003"]
    # k=20: k//10=2 个探索位，按最新优先 p0003,p0002
    r20, _ = svc.recommend("u0020", 20)
    assert [x["item_id"] for x in r20] == base5[:18] + ["p0003", "p0002"]
    assert all(x["rank_source"] == "fresh_exploration" for x in r20[-2:])


def test_fresh_is_capped_at_20_and_full_history_user_sees_new_item():
    svc = _service()
    for idx in range(1, 22):
        svc.add_published(f"新内容{idx}", owner_id="u0021", audit_id=f"a{idx}")
    assert len(svc.fresh) == 20 and svc.fresh[0]["item_id"] == "p0021"
    assert svc.fresh[-1]["item_id"] == "p0002"  # p0001 被20条上限淘汰
    # u0001 已读完全部原始内容，base为空；但仍能看到最新发布内容 p0021 的探索位
    r, _ = svc.recommend("u0001", 3)
    assert [x["item_id"] for x in r] == ["p0021"]
    assert r[0]["rank_source"] == "fresh_exploration"
    assert len(svc.precomputed[svc.user_index["u0001"]]) == 0
