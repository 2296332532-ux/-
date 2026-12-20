# 注释/契约与实现不一致台账（bug ledger）

> 对应任务书“工程内与注释不一致的实现属于任务内容，报告需逐条指出并说明修正依据”。
> 本台账的“修复前”数字来自归档未改代码的重跑输出 `experiments/legacy_baseline/reports/`（另有随附原始报告快照 `experiments/shipped_reports_original/`）；“修复后”数字来自 `reports/task1_*`、`task2_*`、`task3_*`、`task4_*`、`task5_*` 与 `tests/`，可用各脚本重跑。所有改动均未更改 `data/` 原始合成数据。

| 编号 | 位置 | 注释/契约说的 | 基线实际做的 | 修正与依据 | 证据 |
|---|---|---|---|---|---|
| B01 | `ml/supervised.py::LogisticRegression.fit` | 多分类 softmax，损失=交叉熵+0.5·l2·‖w‖²，全批量梯度下降 | 权重梯度用 `X.T @ (P-Y)`（sum），偏置梯度却用 `err.mean(axis=0)`；同一损失的两部分相差样本数 n=675 倍，有效学习率和 L2 相对强度被扭曲 | 统一为平均交叉熵梯度：`dW = X.T@(P-Y)/n + l2*W`，`db = mean(P-Y)`；并记录每 epoch 的 loss/acc 曲线。依据：对 `-log p_y` 求导即 `(P-Y)`，按样本平均后需除以 n | `task1_lr_search.csv`、`task1_lr_history.csv`；固定测试集上原代码 LR 网格最好 0.8728，修正后大量配置到 0.8999（同为最高）；完整搜索见任务 1 |
| B02 | `ml/recommend.py::SocialMF.fit` | 目标含 `+alpha*Σ W_ij‖P_i-P_j‖²`，注释说“让关系紧密的用户向量彼此靠近” | 社交项更新写成 `P_i += lr*alpha*diff`（沿惩罚的反方向，等价于最大化距离）；且目标对 P_i 的梯度应带负号 | 改为 `P_i -= lr*alpha*2*diff`（常数 2 可吸收进 alpha；实验扫描 alpha∈[0,1] 后在 5 个划分上选 0.6）。冷用户与邻居质心平均余弦从 -0.3449 变为 +0.9867；主划分总体 P@10 0.1422→0.1959、冷启动 0.0100→0.0400 | `task2_report.md`、`task2_embedding_geometry.csv`、`task2_alpha_sweep.csv` |
| B03 | `app/main.py::recommend` | 注释：“过滤掉该用户已经交互过的内容，只保留未读候选” | 过滤条件写成 `if R[i, j] > 0`，恰好只保留已经交互过的内容 | 改为只看 `R[i, j] == 0`，并把候选生成放到 `RecommendationService` 中批量预计算；`u0001` 已看全部 60 条时返回空列表而不是重复推已读；推荐/证据审计不再含已交互物品 | `tests/test_explanation_api.py::test_recommend_only_unseen_and_reason_is_traceable`、`task5_explainability_audit.json`（3079 条 0 失败） |
| B04 | `ml/llm_client.py::extract_evidence` | “从原文中抽取出触发该标签的证据片段……片段要真的出现在原文里，且尽量覆盖命中词” | 对所有非 normal 一律 `return text[:12]`（固定前缀，常不含命中词）；`normal` 返回空串 | 新增 `find_evidence_span`：按类别触发词定位其所在小句，返回精确 `[start,end)`；无命中词时退化整段原文（仍是连续原文子串）；normal 返回去首尾空白的原文摘录 | `task3_report.md`：前 200 条证据可回溯 96/200→200/200、偏移精确 200/200；全 900 条 900/900 |
| B05 | `ml/llm_client.py::LLMClient.moderate` | “输出严格 JSON：label/confidence/evidence”，注释宣称有降级 | 未校验标签/置信度/证据；解析失败直接静默 `normal, confidence=0`，无重试、无标记；无论模型给什么 evidence，都被 `extract_evidence` 覆盖；`json.loads` 可能返回非 dict 后 `obj.get` 崩 | 增加 `_parse_json_object`（容忍 ```json 包裹）与 schema/类型/范围/原文子串校验；失败带错误原因重试（默认首次+2 次）；传输失败立即降级；结果含 `evidence_start/end/kind, source, degraded, attempts, attempt_errors`，离线兜底 `source=offline_fallback, degraded=true` 并保留可回溯证据 | `task3_report.md`、`task3_robustness.json`：坏 JSON/假证据→重试成功；始终非法→attempts=3、degraded=true；传输不可用→attempts=1、degraded=true；`tests/test_llm_client.py` 全过 |
| B06 | `ml/llm_client.py::PROFILES / LLMClient.__init__` | mock 是默认离线后端；报告应显示真实使用模型 | `PROFILES` 没有 `mock`，`__init__` 的怪表达式回退到 `local` 的默认模型；基线报告显示“后端 mock / 模型 Qwen2.5-7B-Instruct”，属于虚报模型名 | 将 `mock: ("offline://mock", "rule-mock-v1")` 加入 PROFILES；未知 backend 显式报 ValueError，不再默默指向 local | 修复前 `experiments/legacy_baseline/reports/llm.md` 显示 mock/Qwen2.5；修复后 `task3_report.md` 为 mock/rule-mock-v1；`tests` 断言 |
| B07 | `app/main.py::publish` + 前端 `发布（先审核，再进推荐池）` | 注释/页面：审核通过后才进入推荐池 | 只把审核结果 append 到 audit，从不把通过内容放入候选，也不清缓存；标签 normal 之后内容实际消失在系统里 | 通过审核的 normal 内容创建 `p####` 新条目，进入 `RecommendationService.fresh`；推荐列表末尾留探索位（约 k//10 且至少 1 个槽位，替换末尾若干条），附 `rank_source=fresh_exploration` 与发布证据；`version+=1` + `cache.clear()` 保证下次 MISS | `tests/test_explanation_api.py::test_publish_moderates_then_enters_pool_and_invalidates_cache`；界面演示 `ui_after_publish.png` |
| B08 | `app/main.py::recommend` 理由 + `ml/llm_client.py::explain` | “每条推荐都附带可核验的理由”；可解释性要求真实理由 | 理由写死为“与你关注方向相近的《category》内容”，再交给 LLM 润色；不存在真实依据，属于编造解释 | 不再用 LLM 自由生成推荐理由。`RecommendationService._build_result` 只用 R 中真实交互和 ItemKNN S_eff 计算贡献邻居，写最相关 top-3 的 item_id/标题/相似度/贡献；无历史用户如实写全站热度次数。附结构化 `evidence`，前端完整渲染 `reason` 和邻居 chips | `task5_report.md`、`task5_explainability_audit.json`：对全量 320 用户×前10（3079 条）逐条复算 0 失败；截图 `ui_home.png` |
| B09 | `ml/cluster.py::kmeans / choose_k` | 标准 K-Means 迭代；“遍历候选 k” | `labels` 初始化为全 0，若首轮恰好全部分到簇 0 会在更新质心前误判收敛；`choose_k` 对同一 k 调两次 `kmeans`（耗时翻倍） | 初始 labels=-1 强制第一轮分配；新增 `record_history=True` 返回逐轮 inertia；`choose_k` 每 k 只调用一次；增加 k 越界校验 | `task1_kmeans_history.csv`、`task1_kmeans_search.csv`；`tests/test_core_models.py::test_kmeans_history_silhouette_and_choose_k` |
| B10 | `ml/data.py::build_text_matrix` docstring | 写“词袋 + 二元特征” | 实际仅 unigram 汉字计数（153 维），无 bigram/binary | 判定为注释措辞错误并澄清为“字符 unigram 计数”，不改特征口径，避免把未验证的 bigram 变动混入基线对比 | 特征维数 153 记录于 `task1_summary.json.meta`；任务 1 所有实验使用同一 X |
| B11 | `app/static/index.html` 全部 innerHTML 拼接 | 无直接注释，但输入/发布文本/模型证据都来自不可信文本 | 直接插入 innerHTML：用户发布 `<img onerror=...>` 可在审核记录/推荐标题触发 XSS；证据文字同样未转义 | 新增 `esc()` 对 `&<>"'` 转义，所有 title/reason/evidence/tag/姓名输出均经 esc；`highlight()` 只在偏移和原文子串都验证通过时包 `<mark>`；前端 JS 经 `node --check`、真实 Edge headless 渲染通过 | `tests/test_explanation_api.py::test_html_exposes_evidence_highlight_and_escaping`、`ui_home.png`、`task5_report.md` UI 静态检查全 PASS |

## 任务书 / 随附 reports / 归档原码重跑：三方数字对不上

这不是改代码后才发现：**修复前**就用未改原码重跑过，而且任务书与随附报告彼此也不一致。同一指标的三方对照（均为原始数据的同一个默认种子生成、未改数据）：

| 指标 | 任务书 2.2 | 随附原始 reports 快照 | 未改原码重跑（Anaconda Python 3.14.6 / NumPy 2.4.6） | 未改原码重跑（bundled Python 3.12.14 / NumPy 2.3.5） |
|---|---|---|---|---|
| 有监督最优 Macro-F1 | KNN k=3 **0.9055** | LR 两组与 NB 并列 **0.8999**；KNN k=5/k=9 0.8951，k=3 0.8711 | NB 0.8999；LR 最好仅 0.8728；KNN k=9 0.8951，k5 0.8903，k3 0.8767 | NB 0.8999；LR 最好 0.8789；KNN k5/k9 0.8951，k3 0.8711 |
| K-Means 最优 silhouette（k=2） | **0.2712** | **0.1432** | **0.1432** | **0.1432** |
| MF / SocialMF 的 P@10 | 0.1709 / 0.1528 | 0.1659 / 0.1569 | 0.1781 / 0.1422 | 0.1781 / 0.1422 |
| SocialMF 冷启动 P@10 | 0.01 | 0.01 | 0.01 | 0.01 |
| LLM Accuracy / Macro-F1 / 证据 | 0.825 / 0.8091 / 96-200 | 三项一致 | 三项一致 | 三项一致 |

可以排除的猜测：

1. **不是数据被换/被改。** 修复前归档的 `data/` 与 `scripts/gen_data.py` 默认种子（20260101）重新生成的六个 CSV 逐文件 SHA-256 相同；所有重跑固定 seed，连续重跑结果一致（仅耗时字段不同）。
2. **任务书 KNN 数字可能来自另一次划分/旧版本，但不是当前固定 seed=7 的输出。** 额外探针（`scripts/diagnose_baseline_gap.py` → `reports/baseline_discrepancy_probe.json`）在归档原码上只把 `train_test_split` 的 seed 从 7 换成 0..99：KNN k=3 的 Macro-F1 在 0.8271–0.9212 之间（均值 0.8748），其中 5 个 seed 达到 ≥0.9055；任务书的 0.9055 落在正常波动范围内（偏高分位），所以完全可能是另一次随机划分/旧数据版本的结果，但不能由当前仓库固定 seed=7 的代码得到。随附报告则是当前代码格式且 KNN 值在 3.12 重跑下逐项一致，二者不是同一次运行。任务书和随附报告的 MF/SocialMF 数字也可能是不同划分/旧版本或环境差异；任务包无版本记录，无法锁定唯一来源。
3. **一部分小差异确实来自数值环境（已用受控实验确认）。** 只把 Python/NumPy 从 3.14.6/2.4.6 换成 3.12.14/2.3.5、代码数据完全不动：KNN k5/k9 就从 0.8903 变回随附报告的 0.8951，k3 从 0.8767 变回 0.8711；逻辑回归各配置又整体变了（最好 0.8728 vs 0.8789），MF/SocialMF 则与 3.14 重跑相同（0.1781/0.1422），仍不同于随附报告的 0.1659/0.1569。原因与基线实现的不稳定因素一致：LR 的权重梯度用 sum、bias 用 mean（未按样本平均的尺度失衡训练），KNN 在离散/相近距离上的 float32 投票顺序可能翻转；MF/SocialMF 是逐样本 SGD，浮点舍入会改变后续排名。两种环境的重跑报告存档在 `experiments/legacy_baseline/reports/`（3.14）与 `experiments/legacy_baseline_py312_reports/`（3.12），后者带环境说明 README。
4. **K-Means 的差异不是数值误差，也不是初始化运气。** 它在两种环境都稳定得到 0.1432，且随附原始报告也是 0.1432；额外探针（`baseline_discrepancy_probe.json`）把初始化种子扩到 300 个（归一化后实际口径），最高只有 0.143387；直接对未归一化 0/1 矩阵跑 800 个初始化，最高 0.269378（均值 0.261657），仍达不到 0.2712；任务 1 的 11 种子敏感性对照（`task1_summary.json.kmeans_representation_sensitivity`）同样一致。说明任务书的 0.2712 更可能对应另一种特征口径/实现/数据版本（或笔误），不能由当前 `ml/train.py` 的归一化口径或随机初始化复现。

**时间戳线索**：`docs/实验任务书.md` 的写入时间 14:56:32 早于随附 reports 的 14:56:39–41，而任务书 docx 内部修改时间为 14:56:58（由 LibreOffice/Linux 导出）。也就是说，很可能是先把旧数字写进任务书，再运行代码生成后来随附的 reports，没有回头同步基线表——与三方数值对照吻合，但仅是合理推断，不是确证。

**处理原则**：不修改数据、不挑种子凑数、不照抄任务书；报告采用可复现的归档原码本机重跑值作为“基线”，并在所有表中区分“任务书标称/随附报告/本机实测”。修复后的数字全部来自我们自己的固定种子脚本与输出文件。答辩若被问，建议向老师展示此三方对照并确认任务书基线对应的版本/环境。

相关快照与输出：`experiments/shipped_reports_original/`（任务包随附原始报告）、`experiments/legacy_baseline/`（未改原始代码归档，含 3.14 重跑后的 reports）、`experiments/legacy_baseline_py312_reports/`（3.12 重跑冻结快照，含 README）、`reports/task1_summary.json`（记录环境与口径）、`reports/baseline_discrepancy_probe.json`（split seed 与 KMeans 初始化探针）。

## 未列为 bug（避免过度解读）

- KNN 的距离倒数加权、高斯 NB 的对数后验、CART 的 Gini 分裂在当前代码中与各自 docstring 基本一致，未发现需要修改的明确错误。
- 基线 `ENGINE["cache"]` 是真实存在的朴素 dict 缓存，并非“没有缓存”。任务 4 的改造是把它升级为有上限、有版本失效、配合批处理的实现，并诚实区分暖命中（本来就快）与冷未命中（优化收益最大）的 P95。
- 任务 2 的 CS-Hybrid 是系统级冷启动回退策略（修正 SocialMF+ItemKNN 融合用于暖用户，冷用户按 1 条/2 条历史分别走类别先验/ItemKNN），不是声称“单改一个公式所有指标都最优”。
