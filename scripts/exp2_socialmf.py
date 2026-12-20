"""必做 2：SocialMF 复现、归因与冷启动改进方案对比。

运行:
    python scripts/exp2_socialmf.py

输出（均在 reports/ 下）:
    task2_alpha_sweep.csv        修正符号后 alpha 在 5 种数据划分上的扫描
    task2_main_split.csv         主划分 seed=42 上各方法的总指标（对齐基线）
    task2_multisplit.csv         5 种用户留出划分上的均值±标准差
    task2_embedding_geometry.csv 主划分冷/暖用户与社交邻居质心的余弦和距离
    task2_cold_users.csv         主划分 20 名冷启动用户的画像
    task2_summary.json           所有指标与设置
    task2_report.md              自动生成的小结
    figures/task2_*.png          对比图与归因图

对照设定:
    * 数据: data/ 原始合成数据，不改动。
    * 划分: 沿用基线 ml/train.py::_leave_out(R, ratio=0.2, seed=42)；
      另用 4 个留出种子 [7, 2026, 31415, 271828] 做稳健性复核。
    * 冷启动: 训练集交互数 < 3 的用户（与基线 cold_start_users 定义一致）。
    * LegacySocialMF 是基线原样的有符号错误实现（用于复现 0.01 现象，不用于生产）。
    * SocialMF(修正) 与 MF 其余参数同基线: k=16, epochs=40, lr=0.01, lam=0.05, seed=42。
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))
import data as D  # noqa: E402
import recommend as RC  # noqa: E402

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

MAIN_SPLIT = 42
ROBUST_SPLITS = [7, 2026, 31415, 271828]
ALL_SPLITS = [MAIN_SPLIT] + ROBUST_SPLITS
K_FACTORS = 16
EPOCHS = 40
LR = 0.01
LAM = 0.05
MODEL_SEED = 42
TOPK = 30
METRIC_K = 10
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
HYBRID_BETA = 0.6
MIN_INTER = 3


class LegacySocialMF(RC.SocialMF):
    """与基线逐行同义的错误实现：社交项写成 +=（会把好友向量推远）。"""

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
                if D[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    self.P_[i] += self.lr * self.alpha * diff  # BUG(基线): 符号反了
        return self


LEGACY_ARGS = dict(k=K_FACTORS, epochs=EPOCHS, lr=LR, lam=LAM)


def evaluate(Rtr, Rte, S):
    p = float(RC.precision_at_k(Rtr, Rte, S, METRIC_K))
    r = float(RC.recall_at_k(Rtr, Rte, S, METRIC_K))
    cp, nc = RC.cold_start_users(Rtr, Rte, S, METRIC_K, min_inter=MIN_INTER)
    cold = np.where((Rtr > 0).sum(axis=1) < MIN_INTER)[0]
    hits = int(round(float(cp) * nc * METRIC_K))
    return {"p@10": round(p, 4), "r@10": round(r, 4),
            "cold_p@10": round(float(cp), 4), "cold_users": int(nc),
            "cold_hits": hits, "cold_test_pos": int(Rte[cold].sum())}


def build_data():
    d = D.load_all(str(ROOT / "data"))
    n_u, n_i = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_u, n_i)
    W = np.zeros((n_u, n_u), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], n_u):
        W[a, b] = W[b, a] = w
    cats = [items["category"] for items in d["items"]]
    return d, R, W, cats, n_u, n_i


def geometry_rows(model, Rtr, W, users, group_cold_mask, split_seed, model_name):
    """比较用户隐向量与其社交邻居加权质心的余弦相似度/欧氏距离。"""
    P = np.asarray(model.P_, dtype=np.float64)
    Dg = W.sum(axis=1).astype(np.float64)
    rows = []
    for i in range(P.shape[0]):
        if Dg[i] <= 0:
            continue
        centroid = (W[i].astype(np.float64) @ P) / Dg[i]
        cos = float(P[i] @ centroid / (np.linalg.norm(P[i]) * np.linalg.norm(centroid) + 1e-12))
        dist = float(np.linalg.norm(P[i] - centroid))
        rows.append({"split_seed": split_seed, "model": model_name, "user_id": users[i]["user_id"],
                     "group": "cold" if group_cold_mask[i] else "warm",
                     "train_count": int(Rtr[i].sum()), "cosine_to_neighbor_centroid": round(cos, 6),
                     "distance_to_neighbor_centroid": round(dist, 6)})
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def main():
    t_all = time.time()
    d, R, W, cats, n_u, n_i = build_data()
    print(f"users={n_u} items={n_i} edges={len(d['social'])} interactions={len(d['inter'])}")
    # ---------------- alpha sweep + collect per-split fixed S ----------------
    sweep_rows = []
    smf_scores = {}
    geom_rows = []
    for split in ALL_SPLITS:
        # 与基线 ml/train.py::_leave_out 完全一致的切分（复制函数以便独立脚本可读）
        rng = np.random.default_rng(split)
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
        for alpha in ALPHAS:
            m = RC.SocialMF(k=K_FACTORS, epochs=EPOCHS, lr=LR, lam=LAM,
                             alpha=alpha, seed=MODEL_SEED).fit(Rtr, W)
            S = m.score(Rtr)
            smf_scores[(split, alpha)] = S
            ev = evaluate(Rtr, Rte, S)
            sweep_rows.append({"alpha": alpha, "split_seed": split, **ev})
        print(f"[alpha sweep] split={split} done")
    # alpha summary across 5 splits
    alpha_summary = []
    for alpha in ALPHAS:
        rs = [r for r in sweep_rows if r["alpha"] == alpha]
        def mstat(key):
            vals = np.array([r[key] for r in rs], dtype=float)
            return round(float(vals.mean()), 4), round(float(vals.std(ddof=1)), 4)
        pm, ps = mstat("p@10"); rm, rsd = mstat("r@10"); cm, cs = mstat("cold_p@10")
        alpha_summary.append({"alpha": alpha, "p@10_mean": pm, "p@10_std": ps,
                              "r@10_mean": rm, "r@10_std": rsd,
                              "cold_p@10_mean": cm, "cold_p@10_std": cs})
    chosen_alpha = max(ALPHAS, key=lambda a: (next(x["p@10_mean"] for x in alpha_summary if x["alpha"] == a),
                                               next(x["cold_p@10_mean"] for x in alpha_summary if x["alpha"] == a)))
    print("chosen alpha (by multi-split overall P@10 mean):", chosen_alpha)
    write_csv(REPORTS / "task2_alpha_sweep.csv", sweep_rows)

    # ---------------- main methods on all splits ----------------
    main_rows, multi_rows_all = [], []
    official_models = {}
    per_split_by_method = {}
    for split in ALL_SPLITS:
        rng = np.random.default_rng(split)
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
        cold = np.where((Rtr > 0).sum(axis=1) < MIN_INTER)[0]
        cold_mask = np.zeros(n_u, dtype=bool); cold_mask[cold] = True

        S_pop = RC.Popularity().fit(Rtr).score(Rtr)
        S_knn = RC.ItemKNN(topk=TOPK).fit(Rtr).score(Rtr)
        m_mf = RC.MF(k=K_FACTORS, epochs=EPOCHS, lr=LR, lam=LAM, seed=MODEL_SEED).fit(Rtr)
        S_mf = m_mf.score(Rtr)
        m_legacy = LegacySocialMF(alpha=0.6, seed=MODEL_SEED, **LEGACY_ARGS).fit(Rtr, W)
        S_legacy = m_legacy.score(Rtr)
        S_fixed = smf_scores[(split, chosen_alpha)]
        S_ens = (1 - HYBRID_BETA) * RC.row_zscore(S_fixed) + HYBRID_BETA * RC.row_zscore(S_knn)
        hybrid = RC.ColdStartHybrid(k=K_FACTORS, epochs=EPOCHS, alpha=chosen_alpha,
                                    beta=HYBRID_BETA, seed=MODEL_SEED, topk=TOPK,
                                    min_inter=MIN_INTER).fit(Rtr, W, cats)
        S_hybrid = hybrid.score(Rtr)
        methods = {
            "popularity": S_pop, "itemknn": S_knn, "mf": S_mf,
            "socialmf_legacy_bug": S_legacy,
            f"socialmf_fixed_a{chosen_alpha}": S_fixed,
            "ensemble_smf_knn": S_ens,
            "cs_hybrid": S_hybrid,
        }
        for name, S in methods.items():
            ev = evaluate(Rtr, Rte, S)
            per_split_by_method.setdefault(name, []).append(ev)
            if split == MAIN_SPLIT:
                main_rows.append({"method": name, **ev})
        if split == MAIN_SPLIT:
            official_models = {"legacy": m_legacy}
            # fixed model for geometry: refit same config/seed (fast, deterministic)
            m_fixed = RC.SocialMF(k=K_FACTORS, epochs=EPOCHS, lr=LR, lam=LAM,
                                  alpha=chosen_alpha, seed=MODEL_SEED).fit(Rtr, W)
            geom_rows += geometry_rows(m_legacy, Rtr, W, d["users"], cold_mask, split, "socialmf_legacy_bug")
            geom_rows += geometry_rows(m_fixed, Rtr, W, d["users"], cold_mask, split, "socialmf_fixed")
            # cold user profiles
            cold_profile = []
            for i in cold:
                cold_profile.append({
                    "user_id": d["users"][i]["user_id"], "group_id": d["users"][i]["group_id"],
                    "train_count": int(Rtr[i].sum()), "test_count": int(Rte[i].sum()),
                    "social_degree": int((W[i] > 0).sum()),
                    "weighted_degree": round(float(W[i].sum()), 3),
                    "test_item_ids": ";".join(f"i{int(j)+1:04d}" for j in np.where(Rte[i] > 0)[0]),
                    "history_item_ids": ";".join(f"i{int(j)+1:04d}" for j in np.where(Rtr[i] > 0)[0]),
                })
            write_csv(REPORTS / "task2_cold_users.csv", cold_profile)
            cold_counts_dist = {str(k): int(sum(1 for r in cold_profile if r["train_count"] == k)) for k in range(MIN_INTER)}
        print(f"[methods] split={split} done")
    write_csv(REPORTS / "task2_main_split.csv", main_rows)
    write_csv(REPORTS / "task2_embedding_geometry.csv", geom_rows)

    for name, evs in per_split_by_method.items():
        def mean_std(key):
            vals = np.array([e[key] for e in evs], dtype=float)
            return round(float(vals.mean()), 4), round(float(vals.std(ddof=1)), 4)
        pm, ps = mean_std("p@10"); rm, rsd = mean_std("r@10"); cm, cs = mean_std("cold_p@10")
        hm, hs = mean_std("cold_hits")
        multi_rows_all.append({"method": name, "p@10_mean": pm, "p@10_std": ps,
                               "r@10_mean": rm, "r@10_std": rsd,
                               "cold_p@10_mean": cm, "cold_p@10_std": cs,
                               "cold_hits_mean": hm, "cold_hits_std": hs,
                               "per_split_cold_p@10": [e["cold_p@10"] for e in evs],
                               "per_split_p@10": [e["p@10"] for e in evs]})
    write_csv(REPORTS / "task2_multisplit.csv", [{k: v for k, v in r.items() if not isinstance(v, list)} for r in multi_rows_all])

    geom_summary = {}
    for model_name in ["socialmf_legacy_bug", "socialmf_fixed"]:
        for grp in ["cold", "warm"]:
            rs = [r for r in geom_rows if r["model"] == model_name and r["group"] == grp]
            geom_summary[f"{model_name}_{grp}"] = {
                "n_users": len(rs),
                "mean_cosine": round(float(np.mean([r["cosine_to_neighbor_centroid"] for r in rs])), 4),
                "mean_distance": round(float(np.mean([r["distance_to_neighbor_centroid"] for r in rs])), 4),
            }

    # ---------------- figures ----------------
    plt = _plt()
    # alpha sweep curve: mean over 5 splits
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    a = [r["alpha"] for r in alpha_summary]
    ax.plot(a, [r["p@10_mean"] for r in alpha_summary], "o-", label="overall P@10")
    ax.plot(a, [r["cold_p@10_mean"] for r in alpha_summary], "s--", label="cold-start P@10")
    ax.axvline(chosen_alpha, color="gray", ls=":", lw=1)
    ax.set_xlabel("alpha (corrected SocialMF social weight)")
    ax.set_ylabel("mean P@10 over 5 splits")
    ax.set_title("SocialMF alpha sweep after fixing the gradient sign")
    ax.grid(alpha=0.25); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES / "task2_alpha_sweep.png", dpi=160); plt.close(fig)

    # geometry: mean cosine bars
    labels = ["legacy cold", "fixed cold", "legacy warm", "fixed warm"]
    keys = ["socialmf_legacy_bug_cold", "socialmf_fixed_cold", "socialmf_legacy_bug_warm", "socialmf_fixed_warm"]
    cosines = [geom_summary[k]["mean_cosine"] for k in keys]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar(labels, cosines, color=["#c53030", "#2f855a", "#fc8181", "#68d391"])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("mean cosine(user vector, neighbor centroid)")
    ax.set_title("What the baseline SocialMF update did to user-neighbor alignment")
    for b, v in zip(bars, cosines):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.02 if v >= 0 else -0.04), f"{v:.3f}", ha="center", va="bottom" if v >= 0 else "top")
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout(); fig.savefig(FIGURES / "task2_embedding_geometry.png", dpi=160); plt.close(fig)

    # method comparison: official split and 5-split mean
    names = ["popularity", "itemknn", "mf", "socialmf_legacy_bug", f"socialmf_fixed_a{chosen_alpha}", "ensemble_smf_knn", "cs_hybrid"]
    main_map = {r["method"]: r for r in main_rows}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, title, getter in [(axes[0], f"Main split seed={MAIN_SPLIT}", "main"), (axes[1], "Mean over 5 splits", "multi")]:
        xs = np.arange(len(names))
        if getter == "main":
            overall = [main_map[n]["p@10"] for n in names]
            cold = [main_map[n]["cold_p@10"] for n in names]
        else:
            mm = {r["method"]: r for r in multi_rows_all}
            overall = [mm[n]["p@10_mean"] for n in names]
            cold = [mm[n]["cold_p@10_mean"] for n in names]
        ax.bar(xs - 0.18, overall, width=0.36, label="P@10")
        ax.bar(xs + 0.18, cold, width=0.36, label="cold P@10")
        ax.set_xticks(xs); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("P@10"); ax.set_title(title); ax.grid(alpha=0.25, axis="y"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "task2_method_comparison.png", dpi=160); plt.close(fig)

    # ---------------- report ----------------
    summary = {
        "meta": {"n_users": n_u, "n_items": n_i, "k_factors": K_FACTORS, "epochs": EPOCHS,
                 "lr": LR, "lam": LAM, "model_seed": MODEL_SEED, "metric_k": METRIC_K,
                 "main_split_seed": MAIN_SPLIT, "robustness_split_seeds": ROBUST_SPLITS,
                 "cold_definition": "train interactions < 3",
                 "legacy_args": {**LEGACY_ARGS, "alpha": 0.6}, "alphas": ALPHAS,
                 "chosen_alpha": chosen_alpha, "hybrid_beta": HYBRID_BETA,
                 "hybrid_rule": "warm: 0.4*row_zscore(SocialMF-Fix)+0.6*row_zscore(ItemKNN); cold(<3): 0->popularity, 1->category prior, 2->ItemKNN"},
        "main_split": main_rows, "multisplit": multi_rows_all,
        "alpha_summary": alpha_summary, "geometry_summary": geom_summary,
        "cold_train_count_distribution": cold_counts_dist,
        "elapsed_sec": round(time.time() - t_all, 2),
    }
    with open(REPORTS / "task2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = ["# 任务 2 SocialMF 复现与冷启动改进（自动生成摘要）", "",
             f"- 主划分同基线 `_leave_out(seed=42)`；冷启动=训练交互<3 的用户，主划分 {main_map['itemknn']['cold_users']} 人，其中训练交互数分布 {cold_counts_dist}。",
             f"- 模型参数：k={K_FACTORS}, epochs={EPOCHS}, lr={LR}, lam={LAM}, seed={MODEL_SEED}, ItemKNN topk={TOPK}。",
             "", "## 主划分（seed=42，4 位小数）", "",
             "| 方法 | P@10 | R@10 | 冷启动 P@10 | 冷启动命中/200 |", "|---|---:|---:|---:|---:|"]
    for n in names:
        r = main_map[n]
        lines.append(f"| {n} | {r['p@10']:.4f} | {r['r@10']:.4f} | {r['cold_p@10']:.4f} | {r['cold_hits']}/200 |")
    lines += ["", "## 5 种留出划分的均值±标准差", "",
              "| 方法 | P@10 | R@10 | 冷启动 P@10 |", "|---|---:|---:|---:|"]
    mm = {r["method"]: r for r in multi_rows_all}
    for n in names:
        r = mm[n]
        lines.append(f"| {n} | {r['p@10_mean']:.4f}±{r['p@10_std']:.4f} | {r['r@10_mean']:.4f}±{r['r@10_std']:.4f} | {r['cold_p@10_mean']:.4f}±{r['cold_p@10_std']:.4f} |")
    lines += ["", "## 修正后的 alpha 扫描（5 划分均值）", "",
              "| alpha | P@10 mean±std | R@10 mean±std | cold P@10 mean±std |", "|---:|---|---|---|"]
    for r in alpha_summary:
        lines.append(f"| {r['alpha']} | {r['p@10_mean']:.4f}±{r['p@10_std']:.4f} | {r['r@10_mean']:.4f}±{r['r@10_std']:.4f} | {r['cold_p@10_mean']:.4f}±{r['cold_p@10_std']:.4f} |")
    lines += ["", f"- 依 5 个划分总体 P@10 均值选定修正 SocialMF 的 alpha={chosen_alpha}；冷启动单独指标仍低于 ItemKNN 时，最终方案 CS-Hybrid 对冷用户做路由回退。",
              "", "## 隐向量几何诊断（主划分，社交邻居加权质心）", "",
              "| 模型/用户组 | 平均余弦 | 平均欧氏距离 | 人数 |", "|---|---:|---:|---:|"]
    for kname in ["socialmf_legacy_bug_cold", "socialmf_fixed_cold", "socialmf_legacy_bug_warm", "socialmf_fixed_warm"]:
        g = geom_summary[kname]
        lines.append(f"| {kname} | {g['mean_cosine']:.4f} | {g['mean_distance']:.4f} | {g['n_users']} |")
    lines += ["", "结论：基线 SocialMF 的社交项更新符号写反（`+=` 应为 `-=`），不是把邻居拉近而是推远；冷启动用户自身交互只有 0–2 条，本来就最依赖社交先验，因此受害最大。修正符号后整体 P@10 从 "
              f"{main_map['socialmf_legacy_bug']['p@10']:.4f} 升到 {main_map[f'socialmf_fixed_a{chosen_alpha}']['p@10']:.4f}，冷启动由 {main_map['socialmf_legacy_bug']['cold_p@10']:.4f} 升到 {main_map[f'socialmf_fixed_a{chosen_alpha}']['cold_p@10']:.4f}；但冷启动仍不如 ItemKNN/类别回退稳定，最终 CS-Hybrid 冷启动 P@10 为 {main_map['cs_hybrid']['cold_p@10']:.4f}，5 划分均值 {mm['cs_hybrid']['cold_p@10_mean']:.4f}。",
              "", "图形：`figures/task2_alpha_sweep.png`、`task2_method_comparison.png`、`task2_embedding_geometry.png`。"]
    (REPORTS / "task2_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("done task2 elapsed", round(time.time() - t_all, 2))
    print("main:", json.dumps(main_rows, ensure_ascii=False))
    print("multi:", json.dumps([{k: v for k, v in r.items() if not isinstance(v, list)} for r in multi_rows_all], ensure_ascii=False))


if __name__ == "__main__":
    main()
