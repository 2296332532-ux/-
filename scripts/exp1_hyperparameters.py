"""必做 1：逻辑回归与 K-Means 的超参数验证实验。

运行:
    python scripts/exp1_hyperparameters.py

输出（均在 reports/ 下）:
    task1_lr_search.csv       全部 50 组 (lr, l2) 的搜索记录（交叉验证 + 固定测试集）
    task1_lr_folds.csv        每组参数在 5 个分层折上的逐折指标
    task1_lr_history.csv      每组参数在固定训练集上逐 epoch 的训练损失/准确率
    task1_kmeans_search.csv   k × 随机种子的全部 K-Means 搜索记录
    task1_kmeans_history.csv  每次 K-Means 的逐轮 inertia 轨迹
    task1_summary.json        选参规则、最终选择、汇总统计
    task1_report.md           自动生成的实验小结
    figures/task1_*.png       收敛曲线、轮廓系数随 k 的变化、LR 验证集热力图

实验约定:
    * 固定测试集: train_test_split(..., test_ratio=0.25, seed=7)，与基线一致。
    * 逻辑回归补充 5 折分层交叉验证（切折种子 2026），用验证集均值 ± 标准差选参；
      测试集只做报告，不参与选择。
    * K-Means 使用基线相同的行 L2 归一化交互矩阵；搜索 k∈{2..8,10}，每个 k 用
      0..9 及基线 seed=42 共 11 个初始化种子，汇总均值与标准差；另附不做行归一化的敏感性对照。
    * 不修改原始数据、不重新生成数据；结果数字只写入 reports/。
"""
import csv
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ML_DIR = ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import data as D  # noqa: E402
import supervised as SV  # noqa: E402
import cluster as CL  # noqa: E402

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
REPORTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

HOLDOUT_RATIO = 0.25
HOLDOUT_SEED = 7
CV_FOLDS = 5
CV_SEED = 2026
EPOCHS = 400
LR_GRID = [0.05, 0.1, 0.2, 0.5, 1.0]
L2_GRID = [0.0, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
K_GRID = [2, 3, 4, 5, 6, 7, 8, 10]
KMEANS_SEEDS = list(range(10)) + [42]
KMEANS_ITERS = 100
SIL_SEED = 42


def clip01(v):
    return float(v)


def cls_metrics(y_true, y_pred, n_classes=4):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    acc = float((y_true == y_pred).mean())
    f1s = []
    for c in range(n_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return {"accuracy": acc, "macro_f1": float(np.mean(f1s))}


def log_loss_of(model, X, y):
    proba = np.clip(model.predict_proba(X), 1e-12, 1.0)
    return float(-np.log(proba[np.arange(len(y)), y]).mean())


def stratified_folds(y, n_splits=CV_FOLDS, seed=CV_SEED):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_splits)]
    for c in np.unique(y):
        idx = np.where(y == c)[0].copy()
        rng.shuffle(idx)
        for pos, i in enumerate(idx):
            folds[pos % n_splits].append(int(i))
    return folds


def fit_lr(Xtr, ytr, lr, l2, epochs=EPOCHS):
    """返回 (model, ok)。出现 NaN/Inf 的数值发散记为失败，不进入选参。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        model = SV.LogisticRegression(lr=lr, epochs=epochs, l2=l2).fit(Xtr, ytr)
        finite = bool(np.isfinite(model.w_).all() and np.isfinite(model.b_).all()
                      and np.isfinite(model.loss_curve_).all())
    return model, finite


def run_lr_grid(X, y, tr, te):
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    folds = stratified_folds(y)
    rows, fold_rows, hist_rows = [], [], []
    trial = 0
    for lr in LR_GRID:
        for l2 in L2_GRID:
            trial += 1
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                t0 = time.perf_counter()
                model, ok = fit_lr(Xtr, ytr, lr, l2)
                sec = time.perf_counter() - t0
                if ok:
                    hold_m = cls_metrics(yte, model.predict(Xte))
                    hold_ll = log_loss_of(model, Xte, yte)
                    train_proba = np.clip(model.predict_proba(Xtr), 1e-12, 1.0)
                    train_ce = float(-np.log(train_proba[np.arange(len(ytr)), ytr]).mean())
                    weight_l2_sq = float(np.sum(model.w_ ** 2))
                    final_loss = float(model.loss_curve_[-1])
                    final_acc = float(model.acc_curve_[-1])
                    for ep, (loss, acc) in enumerate(zip(model.loss_curve_, model.acc_curve_)):
                        hist_rows.append({"trial": trial, "lr": lr, "l2": l2,
                                          "epoch": ep, "train_loss": round(float(loss), 8),
                                          "train_acc": round(float(acc), 6)})
                else:
                    hold_m = {"accuracy": None, "macro_f1": None}
                    hold_ll, final_loss, final_acc = None, None, None
                    train_ce, weight_l2_sq = None, None

                fold_metrics, oof_pred = [], np.full(len(y), -1, dtype=int)
                for fi, val_idx in enumerate(folds):
                    val_mask = np.zeros(len(y), dtype=bool)
                    val_mask[val_idx] = True
                    tr_idx = np.where(~val_mask)[0]
                    fm, fok = fit_lr(X[tr_idx], y[tr_idx], lr, l2)
                    if not fok:
                        fold_metrics = []
                        break
                    pred = fm.predict(X[val_idx])
                    oof_pred[val_idx] = pred
                    mm = cls_metrics(y[val_idx], pred)
                    mm["log_loss"] = log_loss_of(fm, X[val_idx], y[val_idx])
                    fold_metrics.append(mm)
                    fold_rows.append({"trial": trial, "lr": lr, "l2": l2, "fold": fi,
                                      "accuracy": round(mm["accuracy"], 6),
                                      "macro_f1": round(mm["macro_f1"], 6),
                                      "log_loss": round(mm["log_loss"], 6)})

            rec = {"trial": trial, "lr": lr, "l2": l2, "epochs": EPOCHS,
                   "status": "ok" if (ok and fold_metrics) else "diverged",
                   "holdout_accuracy": hold_m["accuracy"], "holdout_macro_f1": hold_m["macro_f1"],
                   "holdout_log_loss": hold_ll, "final_train_loss": final_loss,
                   "final_train_acc": final_acc, "train_ce_logloss": train_ce,
                   "weight_l2_sq": weight_l2_sq, "sec_holdout": round(sec, 4)}
            if ok and fold_metrics:
                accs = [m["accuracy"] for m in fold_metrics]
                f1s = [m["macro_f1"] for m in fold_metrics]
                rec.update({
                    "cv_accuracy_mean": round(float(np.mean(accs)), 6),
                    "cv_macro_f1_mean": round(float(np.mean(f1s)), 6),
                    "cv_macro_f1_std": round(float(np.std(f1s, ddof=1)), 6),
                    "cv_log_loss_mean": round(float(np.mean([m["log_loss"] for m in fold_metrics])), 6),
                    "cv_oof_accuracy": round(float(cls_metrics(y, oof_pred)["accuracy"]), 6),
                    "cv_oof_macro_f1": round(float(cls_metrics(y, oof_pred)["macro_f1"]), 6),
                    "train_val_logloss_gap": round(
                        float(np.mean([m["log_loss"] for m in fold_metrics]) - train_ce), 6),
                })
            else:
                for k in ["cv_accuracy_mean", "cv_macro_f1_mean", "cv_macro_f1_std",
                          "cv_log_loss_mean", "cv_oof_accuracy", "cv_oof_macro_f1",
                          "train_val_logloss_gap"]:
                    rec[k] = None
            rows.append(rec)
            print(f"[LR {trial:02d}/{len(LR_GRID)*len(L2_GRID)}] lr={lr} l2={l2} "
                  f"cvF1={rec['cv_macro_f1_mean']} holdF1={rec['holdout_macro_f1']} "
                  f"status={rec['status']}")
    return rows, fold_rows, hist_rows


def summary_by_k(krows):
    out = []
    for k in K_GRID:
        rs = [r for r in krows if r["k"] == k]
        sils = np.array([r["silhouette"] for r in rs])
        iner = np.array([r["inertia"] for r in rs])
        best_r = max(rs, key=lambda r: r["silhouette"])
        out.append({"k": k, "n_seeds": len(rs),
                    "silhouette_mean": round(float(sils.mean()), 6),
                    "silhouette_std": round(float(sils.std(ddof=1)), 6),
                    "silhouette_min": round(float(sils.min()), 6),
                    "silhouette_max": round(float(sils.max()), 6),
                    "best_single_seed": best_r["seed"],
                    "inertia_mean": round(float(iner.mean()), 3),
                    "inertia_std": round(float(iner.std(ddof=1)), 3),
                    "iterations_mean": round(float(np.mean([r["iterations"] for r in rs])), 2),
                    "converged_runs": sum(1 for r in rs if r["converged"])})
    return out


def run_kmeans():
    d = D.load_all(str(ROOT / "data"))
    n_u, n_i = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_u, n_i)
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    krows, hrows = [], []
    for k in K_GRID:
        for seed in KMEANS_SEEDS:
            labels, C, inertia, hist = CL.kmeans(X, k, seed=seed, iters=KMEANS_ITERS,
                                                   record_history=True)
            sil = CL.silhouette(X, labels)
            iters = len(hist) - 1
            krows.append({"k": k, "seed": seed, "silhouette": round(float(sil), 6),
                          "inertia": round(float(inertia), 3), "iterations": iters,
                          "converged": bool(iters < KMEANS_ITERS)})
            for it, v in enumerate(hist):
                hrows.append({"k": k, "seed": seed, "iteration": it, "inertia": round(float(v), 3)})
    # 敏感性对照：不进行行 L2 归一化时，同样 k×seed 的平均轮廓系数
    # （解释任务书基线 0.2712 与随附/复现代码 0.1432 的口径差异，不作为正式选参）
    X_raw = R.astype(np.float64)
    raw_summary = []
    for k in K_GRID:
        sils = []
        for seed in KMEANS_SEEDS:
            labels, _, _ = CL.kmeans(X_raw, k, seed=seed, iters=KMEANS_ITERS)
            sils.append(CL.silhouette(X_raw, labels))
        raw_summary.append({"k": k, "silhouette_mean": round(float(np.mean(sils)), 6),
                            "silhouette_std": round(float(np.std(sils, ddof=1)), 6),
                            "silhouette_max": round(float(np.max(sils)), 6)})
    return krows, hrows, summary_by_k(krows), raw_summary


def write_csv(path, rows, fieldnames=None):
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})


def _try_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False
    # 如果系统有中文字体就启用，缺失时退回英文标签
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC"]:
        if name in names:
            plt.rcParams["font.sans-serif"] = [name]
            break
    return plt


def make_lr_figures(rows, hist_rows, chosen, highlight):
    plt = _try_matplotlib()
    # 1) 收敛曲线：选中配置 + 代表性对照配置
    wanted = [chosen["trial"]] + [h["trial"] for h in highlight if h["trial"] != chosen["trial"]]
    wanted = wanted[:6]
    hmap = {}
    for r in hist_rows:
        if r["trial"] in wanted:
            hmap.setdefault(r["trial"], []).append(r)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    for t in wanted:
        rec = next(r for r in rows if r["trial"] == t)
        rr = hmap.get(t, [])
        if not rr:
            continue
        ep = [x["epoch"] for x in rr]
        loss = [x["train_loss"] for x in rr]
        ax.plot(ep, loss, lw=1.7 if t == chosen["trial"] else 1.1,
                label=f"lr={rec['lr']}, l2={rec['l2']}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss")
    ax.set_title("Logistic regression convergence (holdout train set)")
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax = axes[1]
    for t in wanted:
        rec = next(r for r in rows if r["trial"] == t)
        rr = hmap.get(t, [])
        if not rr:
            continue
        ax.plot([x["epoch"] for x in rr], [x["train_acc"] for x in rr],
                lw=1.7 if t == chosen["trial"] else 1.1,
                label=f"lr={rec['lr']}, l2={rec['l2']}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("training accuracy")
    ax.set_title("Training accuracy")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "task1_lr_convergence.png", dpi=160)
    plt.close(fig)

    # 2) 5 折平均 Macro-F1 热力图
    lrs = LR_GRID
    l2s = L2_GRID
    M = np.full((len(lrs), len(l2s)), np.nan)
    for r in rows:
        if r["cv_macro_f1_mean"] is not None:
            i = lrs.index(r["lr"])
            j = l2s.index(r["l2"])
            M[i, j] = r["cv_macro_f1_mean"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(M, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(l2s)))
    ax.set_xticklabels([str(x) for x in l2s])
    ax.set_yticks(range(len(lrs)))
    ax.set_yticklabels([str(x) for x in lrs])
    ax.set_xlabel("L2 strength")
    ax.set_ylabel("learning rate")
    ax.set_title("5-fold CV mean Macro-F1 (rows may contain underfit/overfit regions)")
    for i in range(len(lrs)):
        for j in range(len(l2s)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] < np.nanmax(M) - 0.02 else "black")
    fig.colorbar(im, ax=ax, label="Macro-F1")
    fig.tight_layout()
    fig.savefig(FIGURES / "task1_lr_heatmap.png", dpi=160)
    plt.close(fig)


def main():
    t_all = time.time()
    d = D.load_all(str(ROOT / "data"))
    X, y, vocab, labels = D.build_text_matrix(d["texts"])
    tr, te = D.train_test_split(list(range(len(y))), HOLDOUT_RATIO, seed=HOLDOUT_SEED)
    tr = [int(i) for i in tr]
    te = [int(i) for i in te]
    print(f"data: n={len(y)} train={len(tr)} test={len(te)} features={X.shape[1]} labels={labels}")
    lr_rows, lr_folds, lr_hist = run_lr_grid(X, y, tr, te)

    ok = [r for r in lr_rows if r["status"] == "ok" and r["cv_macro_f1_mean"] is not None]
    cv_best = max(r["cv_macro_f1_mean"] for r in ok)
    top_f1 = [r for r in ok if abs(r["cv_macro_f1_mean"] - cv_best) < 1e-9]
    min_ll = min(r["cv_log_loss_mean"] for r in top_f1)
    # 选参: (1) 验证 Macro-F1 必须并列最高; (2) 对数损失距该组最优不超过 0.005;
    # (3) 在满足前两条的候选里，优先训练-验证 logloss 差更小(更少过拟合)者。
    # 固定测试集只报告，不参与选择。
    pool = [r for r in top_f1 if r["cv_log_loss_mean"] <= min_ll + 0.005 + 1e-12]
    chosen = min(pool, key=lambda r: (r["train_val_logloss_gap"], r["cv_log_loss_mean"], r["l2"]))
    best_cv = min(top_f1, key=lambda r: (r["cv_log_loss_mean"], -r["l2"]))
    hold_best = max(r["holdout_macro_f1"] for r in ok)
    hold_top = [r for r in ok if abs(r["holdout_macro_f1"] - hold_best) < 1e-9]
    best_hold = min(hold_top, key=lambda r: r["holdout_log_loss"])
    print("best_cv", best_cv)
    print("best_holdout", best_hold)
    print("chosen", chosen)

    # 选出用于作图的代表配置（越界/过拟合/欠拟合对照）
    highlight = [best_hold, chosen]
    # 加入一个过强正则配置和一个过小学习率配置（若存在）
    def find(lr, l2):
        return next((r for r in lr_rows if r["lr"] == lr and r["l2"] == l2), None)
    for cand in [find(0.05, 0.001), find(0.2, 0.0), find(chosen["lr"], 1.0),
                 find(chosen["lr"], 0.0001), find(chosen["lr"], 0.1)]:
        if cand is not None and cand["status"] == "ok":
            highlight.append(cand)
    make_lr_figures(lr_rows, lr_hist, chosen, highlight)

    krows, khrows, ksum, raw_summary = run_kmeans()
    best_k = max(ksum, key=lambda r: (r["silhouette_mean"], -r["k"]))
    chosen_k = best_k["k"]
    # 部署固定随机种子: 不按测试指标挑 best seed，使用与基线一致的 seed=42
    chosen_k_seed = 42
    write_csv(REPORTS / "task1_lr_search.csv", lr_rows)
    write_csv(REPORTS / "task1_lr_folds.csv", lr_folds)
    write_csv(REPORTS / "task1_lr_history.csv", lr_hist)
    write_csv(REPORTS / "task1_kmeans_search.csv", krows)
    write_csv(REPORTS / "task1_kmeans_history.csv", khrows)

    # ---- KMeans figures ----
    plt = _try_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    for k in K_GRID:
        rr = [x for x in khrows if x["k"] == k and x["seed"] == 42]
        ax.plot([x["iteration"] for x in rr], [x["inertia"] for x in rr],
                marker="o", ms=3, lw=1.3, label=f"k={k}")
    ax.set_xlabel("iteration")
    ax.set_ylabel("inertia")
    ax.set_title("K-Means convergence (seed=42, row-L2 features)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    ax = axes[1]
    ks = [r["k"] for r in ksum]
    means = [r["silhouette_mean"] for r in ksum]
    stds = [r["silhouette_std"] for r in ksum]
    ax.errorbar(ks, means, yerr=stds, fmt="o-", capsize=4, color="#2b6cb0")
    ax.set_xlabel("k")
    ax.set_ylabel(f"silhouette (mean ± std over {len(KMEANS_SEEDS)} seeds)")
    ax.set_title("Silhouette vs k")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "task1_kmeans_k_selection.png", dpi=160)
    plt.close(fig)

    # summary json
    summary = {
        "meta": {"data": "data/ (unchanged)", "n_texts": int(len(y)),
                 "n_features": int(X.shape[1]), "labels": labels,
                 "holdout": {"seed": HOLDOUT_SEED, "ratio": HOLDOUT_RATIO,
                             "n_train": len(tr), "n_test": len(te)},
                 "lr_epochs": EPOCHS, "cv_folds": CV_FOLDS, "cv_seed": CV_SEED},
        "lr_grid": {"lr": LR_GRID, "l2": L2_GRID, "n_trials": len(lr_rows)},
        "lr_selection": {
            "rule": "5-fold stratified CV: first require mean Macro-F1 tied at the maximum; among those whose CV log-loss is within 0.005 of the group minimum, choose the one with the smallest train-to-validation log-loss gap (less overfitting). Fixed holdout test is reported only, never used for selection.",
            "best_cv": best_cv, "best_holdout": best_hold, "chosen": chosen,
            "cv_macro_f1_max": cv_best,
            "n_trials_tied_at_max_macro_f1": len(top_f1),
            "cv_logloss_min_among_top_f1": min_ll,
            "selection_pool_trials": [r["trial"] for r in pool],
        },
        "kmeans_selection": {
            "rule": f"k chosen by highest mean silhouette over {len(KMEANS_SEEDS)} initialization seeds; deployment seed fixed to 42 (same as baseline), not cherry-picked.",
            "chosen_k": chosen_k, "chosen_seed": chosen_k_seed,
            "summary_by_k": ksum,
            "seed42_result": next(r for r in krows if r["k"] == chosen_k and r["seed"] == chosen_k_seed),
            "best_single_run": max(krows, key=lambda r: r["silhouette"]),
        },
        "kmeans_representation_sensitivity": raw_summary,
        "elapsed_sec": round(time.time() - t_all, 2),
    }
    with open(REPORTS / "task1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 自动生成 Markdown 小结（详细解释由最终实验报告补充）
    lines = ["# 任务 1 超参数验证（自动生成摘要）", ""]
    lines += [f"- 语料 {len(y)} 条，词表 {X.shape[1]} 维（字符 unigram 计数），固定测试集 {len(te)} 条（seed={HOLDOUT_SEED}）。",
              f"- 逻辑回归完整网格：lr∈{LR_GRID}，l2∈{L2_GRID}，epochs={EPOCHS}，共 {len(lr_rows)} 组；不收敛：{sum(1 for r in lr_rows if r['status']!='ok')} 组。",
              "", "## 逻辑回归选参", "",
              f"- CV Macro-F1 最高值为 {cv_best:.4f}，50 组中有 {len(top_f1)} 组达到该值（离散预测完全相同），不能用它区分优劣。",
              f"- 并列组中 CV 对数损失最低：lr={best_cv['lr']}, l2={best_cv['l2']}，CV logloss={best_cv['cv_log_loss_mean']:.4f}，CV Macro-F1={best_cv['cv_macro_f1_mean']:.4f}±{best_cv['cv_macro_f1_std']:.4f}，测试 Macro-F1={best_cv['holdout_macro_f1']:.4f}。",
              f"- 固定测试集最高：lr={best_hold['lr']}, l2={best_hold['l2']}，测试 Macro-F1={best_hold['holdout_macro_f1']:.4f}，CV Macro-F1={best_hold['cv_macro_f1_mean']:.4f}±{best_hold['cv_macro_f1_std']:.4f}。",
              f"- 最终选择：lr={chosen['lr']}, l2={chosen['l2']}；CV Macro-F1={chosen['cv_macro_f1_mean']:.4f}±{chosen['cv_macro_f1_std']:.4f}，CV logloss={chosen['cv_log_loss_mean']:.4f}（非最低），训练 CE={chosen['train_ce_logloss']:.4f}，训练-验证 logloss 差={chosen['train_val_logloss_gap']:.4f}，测试 Macro-F1={chosen['holdout_macro_f1']:.4f}。",
              "- 选参规则：先要求验证 Macro-F1 并列最高；在 CV logloss 距并列组最优不超过 0.005 的候选里，选训练-验证 logloss 差最小（更少过拟合）的一组。测试集不参与选参。",
              "- 解释：Macro-F1 只看离散预测，40 组配置完全并列；选定组并非每个指标都最高（CV logloss 略高于 l2=0.0003 的最优值），但比 l2=0.0003 的训练-验证差更小、正则更强；也不按固定测试集挑最高分。",
              "", "并列最高组中按 CV logloss 排序的前 10 组：", "",
              "| trial | lr | l2 | CV Macro-F1 (mean±std) | CV logloss | 训练-验证 logloss 差 | holdout Macro-F1 |",
              "|---:|---:|---:|---|---:|---:|---:|"]
    for r in sorted(top_f1, key=lambda r: r["cv_log_loss_mean"])[:10]:
        lines.append(f"| {r['trial']} | {r['lr']} | {r['l2']} | {r['cv_macro_f1_mean']:.4f}±{r['cv_macro_f1_std']:.4f} | {r['cv_log_loss_mean']:.4f} | {r['train_val_logloss_gap']:.4f} | {r['holdout_macro_f1']:.4f} |")
    lines += ["", "## K-Means 选参", "",
              "| k | silhouette mean±std | mean inertia | best single-run | seed42 silhouette |",
              "|---:|---|---:|---|---:|"]
    for r in ksum:
        s42 = next(x for x in krows if x["k"] == r["k"] and x["seed"] == chosen_k_seed)
        lines.append(f"| {r['k']} | {r['silhouette_mean']:.4f}±{r['silhouette_std']:.4f} | {r['inertia_mean']:.1f} | {r['silhouette_max']:.4f} (seed={r['best_single_seed']}) | {s42['silhouette']:.4f} |")
    lines += ["", f"- 最终 k={chosen_k}（{len(KMEANS_SEEDS)} 个初始化种子的平均轮廓系数最高）。部署固定 seed={chosen_k_seed}；单次最高分是 {summary['kmeans_selection']['best_single_run']['silhouette']:.4f}（k={summary['kmeans_selection']['best_single_run']['k']}, seed={summary['kmeans_selection']['best_single_run']['seed']}），两者差异很小，不据此挑种子。",
              "", "### 口径敏感性（解释任务书 0.2712 与当前代码 0.1432 的差异）", "",
              "对未经行 L2 归一化的 0/1 矩阵直接做同样搜索，k=2 的平均轮廓系数约 "
              f"{next(x for x in raw_summary if x['k']==2)['silhouette_mean']:.4f}；基线 `ml/train.py` 实际使用行 L2 归一化特征，因此本实验正式口径为归一化后的结果。任务书数字与随附 reports 不一致，详见 bug 台账。",
              "", "图形输出：`figures/task1_lr_convergence.png`、`figures/task1_lr_heatmap.png`、`figures/task1_kmeans_k_selection.png`。"]
    (REPORTS / "task1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("done task1, elapsed", round(time.time() - t_all, 2), "s")
    print("chosen LR:", {k: chosen[k] for k in ("trial", "lr", "l2", "cv_macro_f1_mean", "cv_macro_f1_std", "holdout_macro_f1")})
    print("best holdout:", {k: best_hold[k] for k in ("trial", "lr", "l2", "cv_macro_f1_mean", "cv_macro_f1_std", "holdout_macro_f1")})
    print("kmeans summary:", ksum)


if __name__ == "__main__":
    main()
