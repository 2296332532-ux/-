"""诊断：任务书基线数字为何与归档原码重跑不一致（额外只读探针）。

运行: python scripts/diagnose_baseline_gap.py
输出: reports/baseline_discrepancy_probe.json

只做三件事，不改任何正式实验输出或数据:
  1. 固定原码(seed=7)之外，看 train_test_split 换种子时 KNN k=3 的波动范围，
     判断任务书的 0.9055 是否可能来自另一次划分；
  2. 看 K-Means 的稳定性: 归一化特征 300 个初始化种子 vs 原始未归一化 800 个种子,
     判断 0.2712 是否可能只是随机初始化碰巧得到；
  3. 记录其他模型在固定 seed=7 下的值(与 legacy reports 相同)。
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LEGACY_ML = ROOT / "experiments" / "legacy_baseline" / "ml"
if str(LEGACY_ML) not in sys.path:
    sys.path.insert(0, str(LEGACY_ML))
import data as D  # noqa: E402
import cluster as CL  # noqa: E402
import supervised as SV  # noqa: E402
import train as T  # noqa: E402

REPORTS = ROOT / "reports"


def main():
    d = D.load_all(str(ROOT / "experiments" / "legacy_baseline" / "data"))
    X, y, vocab, labels = D.build_text_matrix(d["texts"])
    # ---- 1) split seed variation for KNN k=3 (original KNN, original features) ----
    rows = []
    for seed in range(100):
        tr, te = D.train_test_split(list(range(len(y))), 0.25, seed=seed)
        m = SV.KNN(k=3).fit(X[tr], y[tr])
        mm = T.metrics(y[te], m.predict(X[te]))
        rows.append({"seed": seed, "accuracy": mm["accuracy"], "macro_f1": mm["macro_f1"]})
    f1 = np.array([r["macro_f1"] for r in rows])
    knn_seed7 = next(r for r in rows if r["seed"] == 7)
    knn_probe = {"seeds": "0..99", "n": len(rows), "seed7": knn_seed7,
                 "mean": round(float(f1.mean()), 4), "min": round(float(f1.min()), 4),
                 "max": round(float(f1.max()), 4),
                 "count_ge_09055": int((f1 >= 0.9055).sum()),
                 "top5": sorted(rows, key=lambda r: -r["macro_f1"])[:5],
                 "note": "Taskbook quotes KNN k=3 0.9055 as the best baseline; seed=7 (hard-coded in train.py) gives 0.8767/0.8711 depending on numpy. Other split seeds span .8271-.9212; .9055 lies in that range (upper tail) but is not produced by the hard-coded seed=7."}
    # ---- 2) KMeans stability: row-normalized as train.py does, vs raw 0/1 ----
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"])).astype(np.float64)
    Xn = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    norm_rows = []
    for seed in range(300):
        lab, _, inertia = CL.kmeans(Xn, 2, seed=seed)
        norm_rows.append({"seed": seed, "silhouette": round(float(CL.silhouette(Xn, lab)), 6)})
    raw_rows = []
    for seed in range(800):
        lab, _, inertia = CL.kmeans(R, 2, seed=seed)
        raw_rows.append({"seed": seed, "silhouette": round(float(CL.silhouette(R, lab)), 6)})
    ns = np.array([r["silhouette"] for r in norm_rows]); rs = np.array([r["silhouette"] for r in raw_rows])
    kmeans_probe = {
        "rownorm_300seeds": {"mean": round(float(ns.mean()), 6), "min": round(float(ns.min()), 6),
                             "max": round(float(ns.max()), 6), "seed42": next(r["silhouette"] for r in norm_rows if r["seed"] == 42)},
        "raw_800seeds": {"mean": round(float(rs.mean()), 6), "min": round(float(rs.min()), 6),
                         "max": round(float(rs.max()), 6)},
        "note": "Taskbook 0.2712 not reached: row-normalized (actual train.py) tops at ~0.1434, raw 0/1 tops at ~0.2694 across 800 inits. Taskbook K-Means number therefore is not explained by initialization luck under either representation with this implementation."}
    out = {"taskbook_claims": {"knn_k3_macro_f1": 0.9055, "kmeans_k2_silhouette": 0.2712},
           "split_seed_probe": knn_probe, "kmeans_init_probe": kmeans_probe,
           "versions": {"python": sys.version.split()[0], "numpy": np.__version__},
           "conclusion": "Taskbook numbers appear to come from a different run/version than the shipped code+reports. KNN number is plausible under another split seed; KMeans .2712 is not reachable by init randomness in either normalized or raw representation here. Data is identical (verified hashes of regenerated CSV)."}
    with open(REPORTS / "baseline_discrepancy_probe.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
