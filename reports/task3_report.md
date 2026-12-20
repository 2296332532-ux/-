# 任务 3 大模型审核模块改造（自动生成摘要）

- 后端：mock / rule-mock-v1（离线规则替身；未调用真实远端模型）。
- 参数：max_retries=2（首次 + 最多 2 次纠正重试）。
- 审核输出 schema：`label, confidence, evidence, evidence_start, evidence_end, evidence_kind, source, degraded, attempts`；失败尝试额外带 `attempt_errors`。

## 前 200 条（与基线同口径）

| 指标 | 基线（随附报告） | 改造后 |
|---|---:|---:|
| Accuracy | 0.825 | 0.8250 |
| Macro-F1 | 0.8091 | 0.8091 |
| 证据可回溯 | 96/200 | 200/200 |
| 偏移量精确匹配 | — | 200/200 |
| 证据非空 | — | 200/200 |
| schema 全字段 + 全部校验通过 | — | 200/200 |
| source 计数 | mock | {'mock': 200} |
| degraded 计数 | 无此字段 | {'False': 200} |
| evidence_kind 分布 | — | {'violation': 89, 'normal_context': 104, 'model_quote': 7} |

> 标签规则与基线 mock 完全一致，因此 Accuracy/Macro-F1 不变是预期结果：本任务的改造点是结构化输出、证据可追溯、重试与降级，不是提升 mock 分类精度。

## 全部 900 条结构自检

- 字段/标签/置信度/证据子串/偏移/证据非空全部通过：900/900；证据子串 900/900，偏移精确 900/900。
- 来源计数：{'mock': 900}；降级：{'False': 900}。

## 故障注入（模拟远端返回值，非真实大模型数据）

| 场景 | 结果 label | degraded | source | attempts | 全部校验通过 |
|---|---|---|---:|---:|---|
| invalid_json_then_valid | ad | False | mock | 2 | True |
| bad_evidence_then_valid | ad | False | mock | 2 | True |
| always_invalid_json | ad | True | offline_fallback | 3 | True |
| confidence_out_of_range | ad | True | offline_fallback | 3 | True |
| invalid_label | ad | True | offline_fallback | 3 | True |
| code_fence_wrapped_json | ad | False | mock | 1 | True |
| normal_with_empty_model_evidence | normal | False | mock | 1 | True |
| transport_unavailable | ad | True | offline_fallback | 1 | True |
| invalid_output_then_transport_unavailable | ad | True | offline_fallback | 2 | True |

- 解析失败/证据不在原文/置信度越界/标签非法都会触发重试；重试耗尽后返回 `degraded=true`、`source=offline_fallback` 的确定性规则结果，仍带可回溯原文证据。
- 传输层不可用时立即标记降级（attempts=1），明确区分“模型结果”与“离线兜底”，不会悄悄当成模型判断。

逐条证据见 `task3_predictions_200.csv`；完整故障注入输出见 `task3_robustness.json`。

> 本文件是离线 mock 评估与故障注入记录。真实 DeepSeek API 同一前 200 条的实测（Accuracy 0.9000 / Macro-F1 0.8989 相对带噪标签，200/200 证据可回溯，0 降级）另见 `task3_deepseek_report.md`、`task3_deepseek_summary.json` 与 `task3_deepseek_subgroups.json`。
