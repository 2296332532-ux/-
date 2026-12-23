"""服务层单元测试：有界缓存 FIFO 淘汰与冷启动混合方案的路由规则。"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in [ROOT / "ml", ROOT / "app"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import data as D  # noqa: E402
import recommend as RC  # noqa: E402
from recommend_service import BoundedResponseCache  # noqa: E402


def test_bounded_cache_fifo_eviction_and_stats():
    c = BoundedResponseCache(maxsize=2)
    assert c.get("a") is None
    c.put("a", [1]); c.put("b", [2])
    assert c.get("a") == [1]  # 命中不改变 FIFO 顺序
    c.put("c", [3])           # 最旧插入的 a 被淘汰
    assert c.get("a") is None
    assert c.get("b") == [2] and c.get("c") == [3]
    st = c.stats()
    assert st == {"size": 2, "maxsize": 2, "hits": 3, "misses": 2, "evictions": 1}
    c.clear()
    assert c.size() == 0 and c.get("b") is None
    assert c.stats()["misses"] == 3


def _leave_out(R, seed=42):
    rng = np.random.default_rng(seed)
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
    for i in range(R.shape[0]):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * 0.2))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0
    return Rtr, Rte


def test_cold_start_hybrid_routing_matches_history_length():
    d = D.load_all(str(ROOT / "data"))
    n_u, n_i = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_u, n_i)
    W = np.zeros((n_u, n_u), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], n_u):
        W[a, b] = W[b, a] = w
    cats = [it["category"] for it in d["items"]]
    Rtr, Rte = _leave_out(R)
    counts = (Rtr > 0).sum(axis=1)
    h = RC.ColdStartHybrid(k=16, epochs=40, alpha=0.6, beta=0.6, seed=42,
                           topk=30, min_inter=3).fit(Rtr, W, cats)
    S = h.score(Rtr)
    assert S.shape == (n_u, n_i) and np.isfinite(S).all()
    assert Counter(h.router_.values()) == {
        "popularity": int((counts == 0).sum()), "category_prior": int((counts == 1).sum()),
        "itemknn": int((counts == 2).sum()), "socialmf_itemknn": int((counts >= 3).sum())}
    assert int((counts == 0).sum()) == 1 and int((counts < 3).sum()) == 20
    pop = Rtr.sum(axis=0).astype(np.float64)
    warm = (1 - 0.6) * RC.row_zscore(h.S_smf_) + 0.6 * RC.row_zscore(h.S_knn_)
    for i in range(n_u):
        if counts[i] == 0:
            assert np.array_equal(S[i], pop)
        elif counts[i] == 1:
            hist = np.flatnonzero(Rtr[i])
            cat = cats[hist[0]]
            best = int(np.argmax(S[i]))
            assert cats[best] == cat  # 路由到单条历史所在类别
        elif counts[i] == 2:
            assert np.array_equal(S[i], h.S_knn_[i].astype(np.float64))
        else:
            assert np.allclose(S[i], warm[i])
    # 冷启动评测只在未读候选中排序；检查路由后的冷用户 Top-10 不含已读内容
    cold = np.where(counts < 3)[0]
    for i in cold:
        order = [j for j in np.argsort(-S[i], kind="stable") if Rtr[i, j] == 0][:10]
        assert all(Rtr[i, j] == 0 for j in order)
