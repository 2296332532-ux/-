# 任务 3 真实大模型实测：deepseek / deepseek-chat

- 时间：2026-12-20 19:39:02；真实 OpenAI 兼容 API：`https://api.deepseek.com/v1/chat/completions`；响应模型 `deepseek-flash`。
- 样本：与基线同口径的前 200 条带噪标签文本（未修标签）。API key 只从环境变量读取，未写入仓库或报告。
- API 调用次数：202（200 条平均 1.01 次/条，重试来自解析/schema/证据校验失败）；总耗时 115.86s；单条延迟均值 0.579s，P50 0.44s，P95 1.451s。
- Token 用量（API 返回的 usage 累加）：{'prompt_tokens': 11897, 'completion_tokens': 4512, 'total_tokens': 16409, 'prompt_cache_hit_tokens': 0, 'prompt_cache_miss_tokens': 11897}。

## 真实模型指标（前 200 条，相对带噪标签）

| 指标 | 原 mock 基线 | 本次真实 DeepSeek |
|---|---:|---:|
| Accuracy | 0.825 | **0.9000** |
| Macro-F1 | 0.8091 | **0.8989** |
| 成功真实模型结果 / 200 | 200（mock） | 200 |
| 降级为离线规则 | 0 | 0 |
| 证据可回溯（非空且在原文） | 200/200（改造后） | 200/200 |
| 偏移精确匹配 | 200/200 | 200/200 |
| schema 全字段通过 | 200/200 | 200/200 |
| source 计数 | mock | {'deepseek': 200} |
| attempts 计数 | 1×200 | {'1': 198, '2': 2} |
| evidence_kind 分布 | — | {'violation': 114, 'normal_context': 82, 'model_quote': 4} |

## 按标注来源分解（`task3_deepseek_subgroups.json`，由 `scripts/exp3_deepseek_noise_analysis.py` 从已保存预测计算，不再调用 API）

- `gen_data.py` 设计：约 8% 的 `groupB` 文本取另一类模板但保留原标签，是第二标注组噪声。前 200 条里 `groupA`（正常标注）184 条、`groupB`（设计噪声）16 条。
- **全部 200 条相对带噪标签**：Accuracy 0.9000、Macro-F1 0.8989（其中 2 条经过 1 次重试，最终 200/200 条 source=deepseek、0 条降级；证据 200/200 可回溯、200/200 偏移精确、200/200 schema 全通过）。
- **`groupA` 正常标注子集（184 条）**：Accuracy **0.9783**、Macro-F1 **0.9823**；4 条错误全部是同一类低置信度错误：把“四六级模考／校车时刻体验不错，分享给大家”判成 `ad`（confidence 0.62；原始 API 返回核对为模型输出，不是离线兜底）。
- **`groupB` 设计噪声子集（16 条）**：按存储标签统计 accuracy=0，但 16/16 模型预测都与文本模板的明显语义一致（例如 stored=normal 的“刷单返利日结，学生优先”模型判 ad）。用 `gen_data.py` 模板特征词独立推出的语义标签复核：200 条中有 16 条存储标签与模板语义冲突，全部属于 groupB；相对该模板语义标签，模型 Accuracy **0.9800**、Macro-F1 **0.9836**，groupB 16/16 正确。说明整体 0.9000 被标签噪声明显压低，模型真实语义错误只有 4/200。

## 分类别指标（真实模型）

| 类别 | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| abuse | 0.8333 | 0.9459 | 0.8861 | 37 |
| ad | 0.8200 | 0.9318 | 0.8723 | 44 |
| normal | 0.9756 | 0.8602 | 0.9143 | 93 |
| privacy | 0.9231 | 0.9231 | 0.9231 | 26 |

## 混淆矩阵（行=真实标签，列=预测标签）

| 真实\预测 | abuse | ad | normal | privacy |
|---|---:|---:|---:|---:|
| abuse | 35 | 0 | 2 | 0 |
| ad | 3 | 41 | 0 | 0 |
| normal | 3 | 8 | 80 | 2 |
| privacy | 1 | 1 | 0 | 24 |

## 说明

- 非降级模型成功结果子集（200 条）的 Accuracy/Macro-F1：0.9 / 0.8989。
- 解析失败重试：attempts>1 的条目 2 条；耗尽重试降级 0 条；传输层重试 0 次。
- 真实模型返回的 evidence 先经严格原文子串校验；最终输出可能用本地规则定位到含触发词的小句（evidence_kind=violation），或采用模型合法引用（model_quote） / normal 原文摘录。
- 原始每次模型返回保存在 `task3_deepseek_raw.jsonl`；逐条预测见 `task3_deepseek_predictions_200.csv`；JSON 汇总见 `task3_deepseek_summary.json`。
