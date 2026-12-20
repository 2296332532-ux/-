"""三种推荐算法: ItemKNN 基线、矩阵分解 MF、社交正则矩阵分解 SocialMF。

评分统一约定: 输出 (n_users, n_items) 的预测分矩阵, 未交互位置为待推荐候选。
"""
import numpy as np


class Popularity:
    """最热物品基线, 用于确认评测流程本身没问题。"""

    def fit(self, R):
        self.pop_ = R.sum(axis=0)
        return self

    def score(self, R):
        return np.tile(self.pop_, (R.shape[0], 1))


class ItemKNN:
    """物品协同过滤: 用物品共现相似度把用户已交互物品的分值传播开。"""

    def __init__(self, topk=30):
        self.topk = topk

    def fit(self, R):
        # 物品相似度用余弦相似度, 避免热门物品把分数拉高
        num = R.T @ R
        norm = np.sqrt((R ** 2).sum(axis=0))
        self.S_ = num / (norm[:, None] * norm[None, :] + 1e-9)
        np.fill_diagonal(self.S_, 0.0)
        return self

    def effective_similarity(self):
        """返回按每个物品保留 topk 邻居后的相似度矩阵（与 score 使用的一致）。"""
        S = self.S_.copy()
        for j in range(S.shape[0]):
            if self.topk < S.shape[0]:
                keep = np.argsort(S[j])[::-1][:self.topk]
                mask = np.zeros(S.shape[0], dtype=bool)
                mask[keep] = True
                S[j, ~mask] = 0.0
        return S

    def score(self, R):
        return R @ self.effective_similarity()


class MF:
    """矩阵分解: min ||R - P Q^T||^2 + lam * (||P||^2 + ||Q||^2)。"""

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, seed=42):
        self.k, self.epochs, self.lr, self.lam, self.seed = k, epochs, lr, lam, seed

    def fit(self, R):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialMF:
    """社交正则矩阵分解(SocialMF, 课内社交推荐算法)。

    目标: min ||R - P Q^T||^2 + lam*(||P||^2+||Q||^2)
           + alpha * sum_ij W_ij * ||P_i - P_j||^2
    其中 W 为社交关系矩阵, alpha 控制社交正则强度。

    对 P_i 求梯度得到数据项 + 正则项 - 2*alpha*sum_j W_ij(P_i-P_j)。
    基线代码把最后一项写成了 `+=`，等于沿着社交惩罚的**反方向**更新，
    会主动把好友的表示推远；这里改为 `-=`，其余训练顺序保持不变。
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6, seed=42):
        self.k, self.epochs, self.lr = k, epochs, lr
        self.lam, self.alpha, self.seed = lam, alpha, seed

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        D = W.sum(axis=1)
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
                # 社交正则: 让关系紧密的用户向量彼此靠近
                if D[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    # 目标函数对 P_i 的梯度方向为 +2*alpha*diff，梯度下降取负号
                    self.P_[i] -= self.lr * self.alpha * 2.0 * diff
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


def precision_at_k(R_train, R_test, S, k=10):
    """P@K: 在留出集上统计, 候选池排除训练集已交互物品。"""
    n = R_train.shape[0]
    hit = 0.0
    for i in range(n):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (n * k))


def recall_at_k(R_train, R_test, S, k=10):
    hit, total = 0.0, float(R_test.sum())
    for i in range(R_train.shape[0]):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / total) if total else 0.0


def cold_start_users(R_train, R_test, S, k=10, min_inter=3):
    """训练集交互数少于 min_inter 的用户视为冷启动用户, 单独统计 P@K。"""
    cold = np.where((R_train > 0).sum(axis=1) < min_inter)[0]
    if len(cold) == 0:
        return 0.0, 0
    hit = 0.0
    for i in cold:
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (len(cold) * k)), int(len(cold))


def row_zscore(S):
    """按用户(行)做 z-score，便于把量纲不同的两路得分融合。"""
    S = np.asarray(S, dtype=np.float64)
    return (S - S.mean(axis=1, keepdims=True)) / (S.std(axis=1, keepdims=True) + 1e-9)


class ColdStartHybrid:
    """任务 2 的改进方案（CS-Hybrid）。

    思路:
      * 暖用户(训练交互 >= min_inter): 使用修正后的 SocialMF 与 ItemKNN 的
        行 z-score 加权融合，社交正则提供互补信号；
      * 冷启动用户(训练交互 < min_inter): 潜在因子不可靠，按已有时长路由:
          0 条 -> 全站热度;
          1 条 -> 该条内容所属类别的偏好(类别内按全站热度打破并列);
          2 条 -> ItemKNN(用两条交互做协同传播比强行学社交向量更稳)。
    这是冷启动回退策略，而不是声称修正后的 SocialMF 单独解决了冷启动。
    """

    def __init__(self, k=16, epochs=40, alpha=0.6, beta=0.6, seed=42,
                 topk=30, min_inter=3):
        self.k, self.epochs, self.alpha, self.beta = k, epochs, alpha, beta
        self.seed, self.topk, self.min_inter = seed, topk, min_inter

    def fit(self, R, W, item_categories):
        R = np.asarray(R)
        n, m = R.shape
        self.smf_ = SocialMF(k=self.k, epochs=self.epochs, alpha=self.alpha,
                             seed=self.seed).fit(R, W)
        self.knn_ = ItemKNN(topk=self.topk).fit(R)
        S_smf = self.smf_.score(R)
        S_knn = self.knn_.score(R)
        self.S_smf_, self.S_knn_ = S_smf, S_knn
        S = (1.0 - self.beta) * row_zscore(S_smf) + self.beta * row_zscore(S_knn)

        cats = sorted(set(item_categories))
        onehot = np.zeros((m, len(cats)), dtype=np.float32)
        for j, c in enumerate(item_categories):
            onehot[j, cats.index(c)] = 1.0
        counts = (R > 0).sum(axis=1)
        popularity = R.sum(axis=0).astype(np.float64)
        category_scores = (R @ onehot) @ onehot.T

        for i in range(n):
            if counts[i] == 0:
                S[i] = popularity
            elif counts[i] < self.min_inter:
                if counts[i] == 1:
                    # 类别先验为主，加入极小的热度扰动只用来打破类别内并列
                    S[i] = category_scores[i] * 1e6 + popularity / (popularity.max() + 1e-9)
                else:
                    S[i] = S_knn[i]
            # 其余暖用户保留 z-score 融合分数
        self.S_ = S.astype(np.float64)
        self.router_ = {int(i): ("popularity" if counts[i] == 0 else
                                 "category_prior" if counts[i] == 1 else
                                 "itemknn" if counts[i] < self.min_inter else
                                 "socialmf_itemknn") for i in range(n)}
        return self

    def score(self, R):
        return self.S_
