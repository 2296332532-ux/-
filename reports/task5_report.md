# 任务 5 可解释性自动审计（自动生成摘要）

- 逐条核验 3079 条推荐（320 名用户 × 最多前 10 条），失败 0 条。
- 证据策略分布：{'itemknn_neighbors': 3069, 'popularity_fallback': 10}；零历史用户 1 人（走全站热度回退，理由写明互动次数）。
- 其中 14 名用户未读候选不足 10 条（例如满交互用户），因此实际可推荐数少于 10，不会把已读内容塞回列表。
- 每条 itemknn 推荐均核验：候选不在已交互集合；score 可独立复算；evidence.neighbors 的每个 item_id 都真实存在于用户历史；相似度/贡献值等于 ItemKNN topk=30 的 S_eff；top-3 按贡献降序；positive_neighbor_count 正确；reason 引用的标题和相似度数字与 evidence 一致。
- 审核侧 900 条 mock 证据：非空且位于原文、偏移精确的 900/900；evidence_kind 分布 {'violation': 383, 'normal_context': 478, 'model_quote': 39}。

## 前端静态展示检查

- PASS `has_html_escape_helper`
- PASS `renders_recommendation_reason`
- PASS `renders_verifiable_evidence_chips`
- PASS `highlights_audit_evidence_from_offsets`
- PASS `shows_degraded_source_attempts`
- PASS `escapes_dynamic_text_before_innerHTML`

示例（u0020 的前 2 条）：
- **内容42** (i0042, score=12.8098): 你互动过的《内容7》等 28 篇内容与本条相似（最高相似度 0.6528），因此推荐。
  - evidence.type=itemknn_neighbors, neighbors=[('i0007', 0.6528), ('i0012', 0.6488), ('i0017', 0.6101)]
- **内容55** (i0055, score=12.1312): 你互动过的《内容40》等 27 篇内容与本条相似（最高相似度 0.6639），因此推荐。
  - evidence.type=itemknn_neighbors, neighbors=[('i0040', 0.6639), ('i0030', 0.6389), ('i0007', 0.595)]

完整机器可读审计见 `task5_explainability_audit.json`；接口/模型/重试/降级回归测试见 `tests/`（运行 `python -m pytest -q`）。
