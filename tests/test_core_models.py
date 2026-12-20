"""修复后的核心算法回归测试（numpy only）。"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))
import cluster as CL  # noqa: E402
import data as D  # noqa: E402
import recommend as RC  # noqa: E402
import supervised as SV  # noqa: E402


def test_logreg_first_step_matches_mean_ce_gradient():
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    y = np.array([0, 1, 1, 0])
    lr, l2 = 0.5, 0.05
    m = SV.LogisticRegression(lr=lr, l2=l2, epochs=1).fit(X, y)
    n, C = len(y), 2
    P0 = np.full((n, C), 1.0 / C)
    Y = np.eye(C)[y]
    err = P0 - Y
    expected_w = -lr * (X.T @ err / n)       # w0=0，正则项初始为 0
    expected_b = -lr * err.mean(axis=0)      # 与 mean CE 对应
    assert np.allclose(m.w_, expected_w)
    assert np.allclose(m.b_, expected_b)
    assert len(m.loss_curve_) == 2 and len(m.acc_curve_) == 2


def test_logreg_converges_and_loss_decreases():
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0]])
    y = np.repeat([0, 1, 2], 50)
    X = centers[y] + rng.normal(0, 0.6, size=(150, 3))
    m = SV.LogisticRegression(lr=0.5, epochs=300, l2=0.01).fit(X, y)
    assert len(m.loss_curve_) == 301
    assert m.loss_curve_[-1] < m.loss_curve_[0]
    assert (m.predict(X) == y).mean() > 0.95
    proba = m.predict_proba(X)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_kmeans_history_silhouette_and_choose_k():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(c, 0.25, size=(30, 2)) for c in [[0, 0], [5, 5], [10, 0]]])
    labels, centers, inertia, history = CL.kmeans(X, 3, seed=0, iters=100, record_history=True)
    assert len(set(labels.tolist())) == 3
    assert centers.shape == (3, 2)
    assert len(history) >= 2
    assert history[-1] <= history[0]
    assert abs(history[-1] - inertia) < 1e-9
    assert CL.silhouette(X, labels) > 0.7
    res = CL.choose_k(X, ks=(2, 3, 4, 5), seed=0)
    assert [r[0] for r in res] == [2, 3, 4, 5]
    assert len(res[0]) == 3
    assert max(res, key=lambda r: r[1])[0] == 3
    # k=1 边界不能崩且轮廓系数为 0
    l1, c1, i1, h1 = CL.kmeans(X, 1, seed=0, record_history=True)
    assert set(l1.tolist()) == {0}
    assert CL.silhouette(X, l1) == 0.0


def test_itemknn_effective_similarity_and_socialmf_sign_fix():
    d = D.load_all(str(ROOT / "data"))
    n_u, n_i = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_u, n_i)
    knn = RC.ItemKNN(topk=30).fit(R)
    S_eff = knn.effective_similarity()
    assert np.allclose(knn.score(R), R @ S_eff)
    # 每行至多 topk 个非零值（对角线已置零）
    assert int((S_eff > 0).sum(axis=1).max()) <= 30

    # 复现契约：修正符号 + alpha=0.6 时，主划分 seed=42 的指标应与报告一致
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
    rng = np.random.default_rng(42)
    for i in range(n_u):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * 0.2))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0
    W = np.zeros((n_u, n_u), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], n_u):
        W[a, b] = W[b, a] = w
    m = RC.SocialMF(k=16, epochs=40, alpha=0.6, seed=42).fit(Rtr, W)
    S = m.score(Rtr)
    assert abs(RC.precision_at_k(Rtr, Rte, S, 10) - 0.1959) < 5e-4
    assert abs(RC.cold_start_users(Rtr, Rte, S, 10)[0] - 0.04) < 5e-4
    # 修正后的社交项应该把冷用户向量拉向邻居质心，而不是推远
    cold = np.where((Rtr > 0).sum(axis=1) < 3)[0]
    P = np.asarray(m.P_, dtype=np.float64)
    cosines = []
    for i in cold:
        centroid = (W[i].astype(np.float64) @ P) / W[i].sum()
        cosines.append(P[i] @ centroid / (np.linalg.norm(P[i]) * np.linalg.norm(centroid) + 1e-12))
    assert float(np.mean(cosines)) > 0.9
