"""服务层并发回归：多线程同时触发推荐缓存 miss/hit 时结果稳定、计数一致。"""
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in [ROOT / "ml", ROOT / "app"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import data as D  # noqa: E402
from recommend_service import RecommendationService  # noqa: E402


def test_concurrent_recommend_cache_hits_and_misses_are_consistent():
    d = D.load_all(str(ROOT / "data"))
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    svc = RecommendationService(R, d["users"], d["items"])
    uids = [f"u{i:04d}" for i in range(20, 28)]  # 8 个不同用户，各自独立 cache key
    expected = {u: svc.precomputed[svc.user_index[u]][:5] for u in uids}
    barrier = threading.Barrier(len(uids))

    def worker(uid):
        barrier.wait()
        out = []
        for _ in range(20):
            items, tm = svc.recommend(uid, 5)
            out.append((items, tm["cache_hit"]))
        return uid, out

    with ThreadPoolExecutor(max_workers=len(uids)) as ex:
        results = list(ex.map(worker, uids))
    total = 0
    for uid, out in results:
        assert all(items == expected[uid] for items, _ in out)
        assert sum(1 for _, hit in out if hit) == 19  # 每个 uid 第一次 miss，其后 19 次 hit
        total += len(out)
    st = svc.cache.stats()
    assert st["hits"] == 152 and st["misses"] == 8 and st["evictions"] == 0
    assert st["hits"] + st["misses"] == total == 160 and st["size"] == 8
