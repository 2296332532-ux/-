"""推荐服务层：批量预计算 Top-K、响应缓存、可核验推荐理由（任务 4/5）。

设计要点
--------
* 启动时一次性完成 ItemKNN 相似度与全体用户候选排序（批处理），
  请求路径只做 O(1) 字典/切片访问；不再像基线那样每次缓存未命中都
  对全部 320×60 打分矩阵重新做一次 `score(R)`。
* 响应缓存为带上限的 FIFO 字典（内核仍是 dict，命中不做 move_to_end），
  缓存键包含服务版本号；审核通过的新发布内容会使版本 +1 并清空缓存。
* 每条推荐的 `reason` 只使用可由训练交互矩阵 `R` 核验的事实：
  真实互动过的邻居物品及相似度、或全站互动次数/类别计数，绝不写死
  “与你关注方向相近”再由大模型自由发挥。`evidence` 给出可复查的字段。
* 审核通过的用户发布内容进入“新鲜探索位”（仅占推荐列表末尾少量槽位），
  同时清空响应缓存，修复基线“说进入推荐池但其实没进入”的不一致。

只依赖 numpy 与 ml/recommend.py，方便单元测试与性能脚本直接调用。
"""
import sys
import threading
import time
from collections import Counter

import numpy as np

_ML = __file__.replace("\\", "/").rsplit("/app/", 1)[0] + "/ml"
if _ML not in sys.path:
    sys.path.insert(0, _ML)
import recommend as RC  # noqa: E402


class BoundedResponseCache:
    """带上限的响应缓存。纯 dict 命中路径，超出上限时按插入顺序淘汰最旧项。"""

    def __init__(self, maxsize=4096):
        self.maxsize = int(maxsize)
        self._data = {}
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key):
        with self._lock:
            if key in self._data:
                self.hits += 1
                return self._data[key]
            self.misses += 1
            return None

    def put(self, key, value):
        with self._lock:
            self._data[key] = value
            while len(self._data) > self.maxsize:
                self._data.pop(next(iter(self._data)))
                self.evictions += 1

    def clear(self):
        with self._lock:
            self._data.clear()

    def size(self):
        with self._lock:
            return len(self._data)

    def stats(self):
        with self._lock:
            return {"size": len(self._data), "maxsize": self.maxsize,
                    "hits": self.hits, "misses": self.misses, "evictions": self.evictions}


def _ms(ns):
    return round(ns / 1_000_000.0, 6)


class RecommendationService:
    """ItemKNN 推荐服务：启动批量预计算 + 响应缓存 + 可核验解释。"""

    def __init__(self, R, users, items, topk=30, max_k=50, cache_size=4096):
        t_all = time.perf_counter_ns()
        self.R = np.asarray(R, dtype=np.float32)
        self.users = users
        self.items = items
        self.n_users, self.n_items = self.R.shape
        self.user_ids = [u["user_id"] for u in users]
        self.user_index = {uid: i for i, uid in enumerate(self.user_ids)}
        self.max_k = int(max_k)
        self.cache = BoundedResponseCache(cache_size)
        self._lock = threading.RLock()
        self.version = 0
        self._next_pub = 1
        self.fresh = []  # 最新发布的已通过审核内容（新建在前）

        t0 = time.perf_counter_ns()
        self.rec = RC.ItemKNN(topk=topk).fit(self.R)
        self.S_eff = self.rec.effective_similarity()
        t1 = time.perf_counter_ns()
        self.popularity = self.R.sum(axis=0).astype(np.float64)
        base_scores = (self.R @ self.S_eff).astype(np.float64)
        self.row_zero_history = (self.R.sum(axis=1) <= 0)
        for i in range(self.n_users):
            if self.row_zero_history[i] or float(base_scores[i].max()) <= 0:
                base_scores[i] = self.popularity
        self.raw_scores = base_scores
        t2 = time.perf_counter_ns()

        # ---- 批处理：为全部用户一次性排序、过滤已交互、生成可核验解释 ----
        self.ranked = []
        self.precomputed = []
        for i in range(self.n_users):
            order = np.argsort(-self.raw_scores[i], kind="stable")
            ranked = [int(j) for j in order if self.R[i, j] == 0][: self.max_k]
            self.ranked.append(ranked)
            self.precomputed.append([self._build_result(i, j) for j in ranked])
        t3 = time.perf_counter_ns()
        self.warmup_sec = round((t3 - t_all) / 1e9, 6)
        self.warmup_stages_ms = {"fit_similarity": _ms(t1 - t0), "batch_score": _ms(t2 - t1),
                                 "batch_rank_and_explain": _ms(t3 - t2)}
        self.total_item_recommendations = sum(len(x) for x in self.precomputed)

    # ---------- 可核验解释 ----------
    def _build_result(self, i, j):
        item = self.items[j]
        score = round(float(self.raw_scores[i, j]), 4)
        history = np.nonzero(self.R[i] > 0)[0]
        base = {"item_id": item["item_id"], "title": item["title"],
                "category": item["category"], "score": score}
        if len(history) == 0 or float(np.max(self.R[i] * self.S_eff[:, j])) <= 0:
            # 无历史交互（或没有正相似证据）时诚实走热度回退
            count = int(self.R[:, j].sum())
            reason = f"暂无足够的个性化互动记录，按全站热度推荐：已有 {count} 位同学互动过。"
            base["reason"] = reason
            base["evidence"] = {"type": "popularity_fallback", "item_id": item["item_id"],
                                "interaction_count": count, "user_history_size": int(len(history))}
            base["rank_source"] = "popularity_fallback"
            return base

        contrib = self.R[i].astype(np.float64) * self.S_eff[:, j].astype(np.float64)
        positive = np.where(contrib > 0)[0]
        top = sorted((int(l) for l in positive), key=lambda l: -contrib[l])[:3]
        neighbors = []
        for l in top:
            neighbors.append({"item_id": self.items[l]["item_id"],
                              "title": self.items[l]["title"],
                              "similarity": round(float(self.S_eff[l, j]), 4),
                              "contribution": round(float(contrib[l]), 4)})
        m = int(len(positive))
        top0 = neighbors[0]
        if m == 1:
            reason = f"你互动过《{top0['title']}》，它与本条内容的相似度为 {top0['similarity']:.4f}，因此推荐。"
        else:
            reason = (f"你互动过的《{top0['title']}》等 {m} 篇内容与本条相似"
                      f"（最高相似度 {top0['similarity']:.4f}），因此推荐。")
        base["reason"] = reason
        base["evidence"] = {"type": "itemknn_neighbors", "item_id": item["item_id"],
                            "user_history_size": int(len(history)),
                            "positive_neighbor_count": m,
                            "neighbors": neighbors,
                            "similarity_definition": "ItemKNN item-item cosine on training R; score = sum of contributions"}
        base["rank_source"] = "itemknn_neighbors"
        return base

    # ---------- 发布内容进入推荐池 ----------
    def add_published(self, text, owner_id="anonymous", audit_id=None):
        """审核通过后调用：创建新内容并放入探索位，同时使响应缓存失效。"""
        with self._lock:
            iid = f"p{self._next_pub:04d}"
            self._next_pub += 1
            clean = " ".join(str(text).split())
            title = clean if len(clean) <= 24 else clean[:24] + "…"
            created_at = time.strftime("%Y-%m-%d %H:%M:%S")
            item = {"item_id": iid, "title": title, "category": "校园动态",
                    "owner_id": owner_id, "text": str(text), "created_at": created_at}
            result = {"item_id": iid, "title": title, "category": item["category"],
                      "score": 0.0,
                      "reason": "刚通过审核的新发布内容，互动数据还很少，作为探索内容展示。",
                      "evidence": {"type": "fresh_published", "item_id": iid,
                                   "owner_id": owner_id, "created_at": created_at,
                                   "audit_id": audit_id, "moderation_label": "normal"},
                      "rank_source": "fresh_exploration"}
            self.fresh.insert(0, result)
            if len(self.fresh) > 20:
                self.fresh = self.fresh[:20]
            self.version += 1
            self.cache.clear()
            return item

    def _apply_fresh(self, base, k):
        with self._lock:
            if not self.fresh:
                return base
            fresh = list(self.fresh)
        slots = min(len(fresh), max(1, k // 10))
        keep = max(0, len(base) - slots)
        return list(base[:keep]) + fresh[:slots]

    # ---------- 在线查询 ----------
    def recommend(self, user_id, k):
        """返回 (recommendations, timing_dict)。键含版本号，发布后自动换新。"""
        i = self.user_index[user_id]
        t0 = time.perf_counter_ns()
        key = (self.version, i, int(k))
        cached = self.cache.get(key)
        t1 = time.perf_counter_ns()
        lookup_ms = _ms(t1 - t0)
        if cached is not None:
            return cached, {"cache_hit": True, "lookup_ms": lookup_ms, "score_ms": 0.0,
                            "rank_ms": 0.0, "explain_ms": 0.0, "cache_store_ms": 0.0,
                            "total_ms": _ms(time.perf_counter_ns() - t0)}
        base = self.precomputed[i][: int(k)]
        t2 = time.perf_counter_ns()
        out = self._apply_fresh(list(base), int(k))
        t3 = time.perf_counter_ns()
        self.cache.put(key, out)
        t4 = time.perf_counter_ns()
        timing = {"cache_hit": False, "lookup_ms": lookup_ms,
                  "score_ms": 0.0,  # 打分矩阵已在初始化时批量算好
                  "rank_ms": _ms(t2 - t1),  # 取预排序切片
                  "explain_ms": _ms(t3 - t2),  # 仅合并新鲜内容；理由已在 warmup 批量生成
                  "cache_store_ms": _ms(t4 - t3),
                  "total_ms": _ms(t4 - t0)}
        return out, timing

    def recommend_batch(self, user_ids, k):
        """批量接口：一次调用返回多个用户的结果，复用同一预计算索引/缓存。"""
        t0 = time.perf_counter_ns()
        results, timings = [], []
        for uid in user_ids:
            items, tm = self.recommend(uid, k)
            results.append({"user_id": uid, "items": items})
            timings.append(tm)
        total_ns = time.perf_counter_ns() - t0
        tm = {"n_users": len(user_ids),
              "total_ms": _ms(total_ns),
              "per_user_ms": _ms(total_ns / max(1, len(user_ids))),
              "cache_hits": sum(1 for x in timings if x.get("cache_hit"))}
        return results, tm

    def stats(self):
        return {"warmup_sec": self.warmup_sec,
                "warmup_stages_ms": self.warmup_stages_ms,
                "cache": self.cache.stats(), "version": self.version,
                "fresh_count": len(self.fresh),
                "max_k": self.max_k, "precomputed_recommendations": self.total_item_recommendations}
