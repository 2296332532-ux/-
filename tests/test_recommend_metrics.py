"""推荐评测指标的小矩阵手算回归：precision/recall/cold-start 候选排除与分母口径。"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))
import recommend as RC  # noqa: E402


def test_precision_and_recall_exclude_seen_and_count_hits():
    Rtr = np.zeros((2, 4)); Rte = np.zeros((2, 4))
    Rtr[0, 0] = 1; Rtr[1, 3] = 1
    Rte[0, 1] = 1; Rte[1, 0] = 1; Rte[1, 2] = 1
    S = np.array([[10., 9., 8., 7.], [9., 1., 2., 10.]])
    # row0 top2 unseen: i1(hit), i2; row1: i0(hit), i2(hit) -> 3 hits
    assert RC.precision_at_k(Rtr, Rte, S, k=2) == 0.75
    assert RC.recall_at_k(Rtr, Rte, S, k=2) == 1.0
    # k=1: row0 i1 hit, row1 i0 hit -> 2 hits / (2*1); recall 2/3
    assert RC.precision_at_k(Rtr, Rte, S, k=1) == 1.0
    assert abs(RC.recall_at_k(Rtr, Rte, S, k=1) - 2 / 3) < 1e-12
    # 如果某行无测试正例，召回分母为全测试集总正例；空测试集返回 0
    assert RC.recall_at_k(Rtr, np.zeros_like(Rte), S, k=2) == 0.0


def test_cold_start_users_uses_lt3_train_history_and_returns_count():
    Rtr = np.zeros((3, 4)); Rte = np.zeros((3, 4))
    Rtr[1, 0] = Rtr[1, 1] = 1
    Rtr[2, 0] = Rtr[2, 1] = Rtr[2, 2] = 1
    Rte[0, 1] = 1; Rte[1, 2] = 1; Rte[2, 3] = 1
    S = np.tile(np.array([[4., 3., 2., 1.]]), (3, 1))
    p, n = RC.cold_start_users(Rtr, Rte, S, k=2, min_inter=3)
    # user0(0 history): unseen order i0,i1 -> i1 hit; user1(2 history): unseen i2,i3 -> i2 hit
    assert n == 2 and p == 0.5
    # 若所有人都 >=3 条历史，返回 (0.0, 0) 而不是除零
    none = np.ones((2, 4))  # counts=4，冷启动为空
    assert RC.cold_start_users(none, Rte[:2], S[:2], k=2, min_inter=3) == (0.0, 0)


def test_row_zscore_shape_and_finite_for_constant_rows():
    S = np.array([[1., 2., 3.], [5., 5., 5.]])
    Z = RC.row_zscore(S)
    assert Z.shape == S.shape
    assert np.all(np.isfinite(Z))
    assert abs(float(Z[0].mean())) < 1e-9
    assert np.allclose(Z[1], 0.0)
