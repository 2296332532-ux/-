"""K-Means 与轮廓系数, 用于用户分群与分群数选择。"""
import numpy as np


def kmeans(X, k, seed=42, iters=100, record_history=False):
    """标准 K-Means: 随机选点初始化 + 最近质心分配 + 质心更新。

    record_history=True 时额外返回每轮分配+更新后的 inertia 轨迹，
    用于超参数实验里的收敛曲线（函数默认返回三元组保持兼容）。
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if not 1 <= k <= n:
        raise ValueError(f"k must be in [1, {n}], got {k}")
    C = X[rng.choice(n, k, replace=False)].copy()
    # 初值必须是不可能出现的类别(基线用全 0，若首轮恰好全分到簇 0 会误判收敛)。
    labels = np.full(n, -1, dtype=int)
    init_inertia = float(((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2).min(axis=1).sum())
    history = [init_inertia]
    inertia = init_inertia
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        new = d.argmin(axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            if (labels == j).any():
                C[j] = X[labels == j].mean(axis=0)
        inertia = float(((X - C[labels]) ** 2).sum())
        history.append(inertia)
    if not history[1:]:
        # 极少见: 首轮就与初值相同(仅可能出现在 k=1 的退化情形)
        inertia = float(((X - C[labels]) ** 2).sum()) if labels[0] != -1 else init_inertia
    if record_history:
        return labels, C, float(inertia), history
    return labels, C, inertia


def silhouette(X, labels):
    """轮廓系数, 取值 [-1, 1], 越大表示簇内越紧、簇间越远。"""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if len(set(labels)) < 2:
        return 0.0
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    s = np.zeros(n)
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        if same.sum() == 0:
            s[i] = 0.0
            continue
        a = D[i, same].mean()
        b = min(D[i, labels == c].mean() for c in set(labels) if c != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def choose_k(X, ks=(2, 3, 4, 5, 6, 8), seed=42):
    """遍历候选 k, 返回 [(k, silhouette, inertia), ...]。"""
    out = []
    for k in ks:
        labels, _, inertia = kmeans(X, k, seed)
        out.append((k, silhouette(X, labels), inertia))
    return out
