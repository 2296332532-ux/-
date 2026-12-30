# 校园社群大模型推荐与内容审核平台（课程综合项目完成版）

在教师给定可离线运行基线上完成 **必做 1–5**（重点 1–3，4–5 已一并完成）；选做部分按要求放弃。
原始合成数据 `data/` 未改动；`experiments/legacy_baseline/` 保留未改原始代码用于修复前/后对照。

## 1. 环境与启动

```powershell
# 在 campus_llm_app 目录下；本机用 Anaconda Python 3.14 实测
python -m pip install -r requirements.txt
python -m pytest -q                      # 53 个测试，约 12–13 秒
python app/main.py                       # http://127.0.0.1:8000
```

浏览器打开首页默认用户 `u0020`（有 32 条历史、28 条未读候选）。`u0001` 已经与全部 60 条交互过，
修复候选过滤 bug 后推荐流会诚实显示为空；`u0320` 没有历史，会看到写明了全站热度依据的冷启动推荐。
页面上可以：登录 → 发布内容（广告/辱骂/隐私会被拦截，正常内容通过后进入推荐流末尾“新发布探索位”）
→ 刷新推荐（每条有可核验邻居依据）→ 审核记录（原文中的证据片段 `<mark>` 高亮，显示来源/尝试次数/降级标记）。
接口与答辩自查：[`docs/接口文档.md`](docs/接口文档.md)、[`docs/复现与答辩速查.md`](docs/复现与答辩速查.md)、[`docs/数据字典.md`](docs/数据字典.md)、[`docs/系统架构说明.md`](docs/系统架构说明.md)、[`docs/演示视频脚本.md`](docs/演示视频脚本.md)、[`docs/故障排查与CI说明.md`](docs/故障排查与CI说明.md)；健康检查 `GET /api/health`，批量推荐支持 `GET /api/recommend/batch?user_ids=...` 与 JSON `POST /api/recommend/batch`，审核记录支持 `GET /api/audit?label=ad&source=mock` 过滤与 `GET /api/audit/export?format=jsonl|csv` 导出（前端有筛选与导出按钮），所有响应加基础安全头与 `X-Request-ID`。GitHub Actions（`.github/workflows/tests.yml`）在 push/PR 时运行 pytest、数字一致性校验和本地 HTTP 冒烟；首次失败与修复复盘见故障排查文档。

> 已通过官方 OpenAI 兼容接口实测 **DeepSeek API**（请求 `deepseek-chat`，2026-12-20 前 200 条；API 响应 model 字段为 `deepseek-flash`）。
> 离线 `mock` / `rule-mock-v1` 仍为默认后端，断网演示/单测全部使用 mock；dashscope/zhipu/local/ollama 未实测。API key 只从环境变量 `LLM_API_KEY` 读取，不写入仓库或报告。

## 2. 必做内容与关键结果（数字全部由 `reports/` 下脚本重跑产生）

| 任务 | 做了什么 | 关键结果（完整表见对应报告） |
|---|---|---|
| 1 超参数验证 | 逻辑回归 5×10 网格（lr×L2，50 组，5 折分层 CV + 固定测试集）；K-Means k×11 个初始化种子 | LR 40/50 组 CV Macro-F1 并列最高 0.9084±0.0364；最终综合 CV 对数损失与训练-验证差选 lr=0.05,l2=0.001（CV 0.9084，测试 0.8999），不是按单点最高分挑；KMeans k=2 平均 silhouette 0.1433±0.0001；输出全部搜索 CSV/JSON、收敛曲线、热力图 |
| 2 SocialMF 复现与改进 | 复现冷启动 P@10=0.01；定位社交项更新符号写反；修复后扫描 alpha；新增冷启动感知混合方案 CS-Hybrid | 主划分：原 SocialMF P@10 0.1422/冷启动 0.0100 → 修正版 0.1959/0.0400（冷用户-邻居质心平均余弦 -0.3449→+0.9867）→ CS-Hybrid 0.2169/0.0450；5 个留出划分均值：原 0.1414/0.0110 → 修正 0.1978/0.0330 → CS-Hybrid 0.2165/0.0480（冷启动） |
| 3 大模型审核模块改造 | 结构化 schema（label/confidence/evidence/start/end/kind/source/degraded/attempts）、JSON 校验、最多 2 次纠正重试、传输失败离线降级；重写证据定位为含触发词的小句；**已接真实 DeepSeek API** | mock 前 200 条：Accuracy 0.825、Macro-F1 0.8091（标签规则没变），证据可回溯 96/200→200/200、偏移精确 200/200；全 900 条 schema/证据全部通过；9 个故障注入场景通过。**真实 DeepSeek API 前 200 条：Accuracy 0.9000、Macro-F1 0.8989（相对带噪标签）；202 次调用/16,409 tokens/115.9s，0 条降级，200/200 证据可回溯；按生成模板语义去噪后 Accuracy 0.9800、Macro-F1 0.9836（groupA 184 条 0.9783/0.9823，groupB 16 条标签噪声全被模型按文本语义纠正）** |
| 4 性能优化 | 启动批量预计算全用户 Top-K+理由、带上限/版本失效的响应缓存、`/api/recommend/batch` 批量接口；修复候选过滤；分阶段 `perf_counter_ns` 计时 | 冷缓存直接处理逻辑 P95 0.3983→0.0016 ms（约 249×），基线均值 84.0% 耗时在重复 `score(R)`；HTTP 端到端冷请求 P95 2.1461→1.8069 ms（ASGI/TestClient 固定开销约 1.3 ms 占主导）；每批 32 人 HTTP P95 52.6012→14.7844 ms（约 3.6×）；启动批量预热 0.1637s（基线 0.01s），约 599 次冷请求打平 |
| 5 可解释性 | 推荐理由改用真实 ItemKNN 贡献邻居（item_id/标题/相似度/贡献），零历史走明确热度回退；审核原文证据高亮、来源/降级显示、前端 HTML 转义防 XSS | 全量 320 用户×前 10 共 3079 条推荐逐条程序化复算 0 失败；900/900 审核证据非空且偏移精确；真实 Edge headless 完成“广告拦截→正常发布→推荐池探索位出现→审核记录高亮”截图与 DOM 验证 |

**逐条“注释与实现不一致”的定位/修正依据见 [`reports/bug_ledger.md`](reports/bug_ledger.md)。**
任务书宣称的部分基线数字（如 KNN k=3 0.9055、K-Means 0.2712）无法由给定数据与代码在当前环境复现，
详见台账“差异”一节；本报告只使用实际重跑数字，并用 `experiments/shipped_reports_original/` 与
`experiments/legacy_baseline/reports/` 保留原报告快照和归档原码重跑结果以便核对。

## 3. 一键复现实验

```powershell
python scripts/run_all_experiments.py     # 依次运行 1~5，约 2 分钟，覆盖更新 reports/
# 或单独运行：
python scripts/exp1_hyperparameters.py    # 约 25s；完整搜索日志 + 图 + task1_summary.json
python scripts/exp2_socialmf.py           # 约 75s；5 划分 × alpha 扫描 + 主对比 + 几何诊断
python scripts/exp3_llm_eval.py           # <1s；200/900 条评估 + 9 个故障注入
python scripts/exp4_performance.py        # 约 15s；两个子进程分别测归档基线/当前优化版，原码副本一致性自检
python scripts/exp5_explainability_audit.py
python scripts/data_audit.py              # 数据说明书：规模/长尾/噪声/哈希审计
python scripts/exp3_deepseek_noise_analysis.py   # 只读回放 DeepSeek 标签噪声分组，不联网
python scripts/verify_report_numbers.py   # 报告关键数字与原始输出 20 项交叉校验 → reports/consistency_check.json
python scripts/smoke_http.py              # 启动临时 Uvicorn 走真实本地 HTTP 12 项冒烟 → reports/http_smoke.json
python -m pytest -q                       # 53 项回归测试（含 DeepSeek 已保存结果的离线回放）
```

真实 DeepSeek 评估（可选，需自备密钥；默认 run_all 与离线演示不会调用网络/花钱）：

```powershell
$env:LLM_BACKEND="deepseek"; $env:LLM_MODEL="deepseek-chat"; $env:LLM_API_KEY="<你的 key，别提交到仓库>"
python scripts/exp3_real_llm_eval.py --limit 200 --prefix task3_deepseek    # 2026-12-20 实测耗时约116s，202次调用
python scripts/exp3_deepseek_noise_analysis.py                               # 只读已保存预测，不再调用API
```

关键随机种子/设置（脚本顶部常量，报告 JSON meta 也有记录）：LR/KMeans 任务 1 固定测试集 seed=7、
分层 5 折 seed=2026、KMeans 初始化 seeds=0..9,42；任务 2 主留出 seed=42，稳健性 seeds=7,2026,31415,271828，
model seed=42、k=16、epochs=40、lr=0.01、lam=0.05、alpha=0.6、beta=0.6；任务 3 的 200 条与基线同口径，
故障注入是模拟返回值不是真实模型；真实 DeepSeek 评估为 temperature=0.2、按顺序请求、seed 不适用（服务端可能不完全确定）；任务 4 工作负载 k=10、170 名历史≥10且未读候选≥10的用户、数值库单线程。

## 4. 输出文件索引（均在 `reports/`）

| 文件 | 内容 |
|---|---|
| `task1_summary.json`、`task1_report.md`、`task1_lr_search.csv`、`task1_lr_folds.csv`、`task1_lr_history.csv`、`task1_kmeans_search.csv`、`task1_kmeans_history.csv` | 任务 1 完整网格、逐折/逐 epoch 日志、选择规则、敏感性对照 |
| `task2_summary.json`、`task2_report.md`、`task2_main_split.csv`、`task2_multisplit.csv`、`task2_alpha_sweep.csv`、`task2_embedding_geometry.csv`、`task2_cold_users.csv` | 任务 2 复现/消融/改进实验、冷用户画像、隐向量几何诊断 |
| `task3_summary.json`、`task3_report.md`、`task3_predictions_200.csv`、`task3_robustness.json` | 任务 3 离线 mock 逐条预测、证据偏移、重试/降级故障注入 |
| `task3_deepseek_summary.json`、`task3_deepseek_report.md`、`task3_deepseek_predictions_200.csv`、`task3_deepseek_raw.jsonl`、`task3_deepseek_subgroups.json` | 任务 3 真实 DeepSeek API 实测：逐条预测、原始模型返回、token/延迟、混淆矩阵、按标注来源的标签噪声分析 |
| `task4_benchmark.json`、`task4_report.md`、`task4_samples.csv` | 任务 4 原始耗时样本与汇总、P50/P95 分解 |
| `task5_explainability_audit.json`、`task5_report.md`、`ui_home.png`、`ui_after_publish.png`、`ui_runtime_check.json` | 任务 5 推荐解释逐条审计、真实浏览器渲染/交互验证 |
| `data_audit.json`、`data_audit.md` | 数据说明书自动审计：规模、交互长尾、噪声标记、标签来源、社交图、D4 对齐、六份 CSV 的 SHA-256 |
| `consistency_check.json`、`http_smoke.json` | 20 项报告数字一致性校验、12 项真实本地 Uvicorn HTTP 冒烟结果 |
| `figures/task1_*.png`、`figures/task2_*.png` | 收敛/选择曲线、模型对比图 |
| `bug_ledger.md`、`实验报告.md` | 不一致实现台账、完整实验报告 |
| `supervised.*`、`cluster.*`、`recommend.*`、`llm.*` | 修复后 `ml/train.py --all` 的汇总输出（取代原基线报告；原报告快照在 experiments 下） |

## 5. 代码变更地图

- `ml/supervised.py`：LR 平均交叉熵梯度修正、loss/acc 收敛历史。
- `ml/cluster.py`：KMeans 初始化收敛边界与逐轮 inertia 轨迹；`choose_k` 只算一次。
- `ml/recommend.py`：SocialMF 社交正则符号/梯度修正；新增 `row_zscore` 与 `ColdStartHybrid`（冷启动感知混合方案）；`ItemKNN.effective_similarity()`。
- `ml/llm_client.py`：结构化审核、JSON/字段/证据校验、重试、显式离线降级、证据 span 精确定位、mock profile 修正；真实后端 usage 累加统计（`usage_totals/last_response_model`，不含密钥）。
- `ml/data.py`：仅澄清特征 docstring（unigram 计数），数值逻辑未改、数据未换。
- `app/recommend_service.py`：批量预计算索引、可核验理由生成、有上限可失效缓存、发布内容 exploration 位。
- `app/main.py`：候选过滤修正、发布入池、接口输出原理解释、Server-Timing/X-Cache、批量接口 `/api/recommend/batch`。
- `app/static/index.html`：可核验理由与邻居 chips、审核原文证据高亮、来源/降级/尝试次数、全输出 HTML 转义、移动端基本适配。
- `scripts/exp1..5_*.py`、`scripts/run_all_experiments.py`、`scripts/data_audit.py`、`scripts/verify_report_numbers.py`、`scripts/smoke_http.py`：全部离线实验、数据审计、数字一致性校验、本地 HTTP 冒烟与一键复现；`scripts/exp3_real_llm_eval.py`、`scripts/exp3_deepseek_noise_analysis.py`：真实 DeepSeek 评估/标签噪声分析；`scripts/diagnose_baseline_gap.py`：任务书基线差异诊断；`tests/`：53 项回归测试（含 DeepSeek 离线回放、health/POST批量/audit过滤与导出、安全响应头、X-Request-ID、OpenAPI 合约、手算推荐指标、多线程缓存一致性、缓存淘汰、冷启动路由、新发布探索位槽位/上限、数据哈希/确定性重生成、recovered_errors、UI键盘可访问性/审核标签筛选/导出按钮）；`experiments/legacy_baseline/`：归档原码（只读对照，不参与生产）。

## 6. 诚实边界

- 真实大模型：**DeepSeek 官方 API 已实测**（前 200 条，`deepseek-chat` 请求、响应 `deepseek-flash`；0 降级；带噪标签 Accuracy 0.9000/Macro-F1 0.8989，模板语义去噪 0.9800/0.9836）；未测 dashscope/zhipu/local vLLM/Ollama，未跑真实模型 900 条全量。标签含约 8% 第二标注组设计噪声，去噪口径是按 `gen_data.py` 模板独立推断的参考值，报告同时保留带噪口径，不混为主指标。
- 安全：DeepSeek API key 只临时放在调用进程的环境变量 `LLM_API_KEY` 中，没有写入仓库/报告/CSV/JSONL；建议学生测试完成后在 DeepSeek 平台轮换该密钥。
- `SocialMF` 的冷启动提升来自“修正梯度 + 显式冷启动路由”的系统方案；冷启动只有 20 人/划分，指标波动较大，
  已用 5 个留出划分均值±标准差披露，不能把某一划分的个别命中差异当成显著优越。
- 性能数字是本机一次基准运行的实测，受机器负载影响；脚本固定工作负载、线程数和采样轮次，原始样本已保存，重跑可能在小数位抖动。基线本来就有缓存，暖命中的速度不应算作本次优化收益。
- Git：`main` 已推送到私有 GitHub 仓库 <https://github.com/2296332532-ux/-.git> 并跟踪 `origin/main`；提交历史按主题整理，后续按学生节奏继续分次提交。早期用于 review 的 22 次细粒度提交仅保存在本地分支 `backup/ai-22-commits`（未推送）。本机本地身份为 `PUDOU <2296332532@qq.com>`。
  任务书要求的“两人账号交错 ≥40 次提交”仍无法由一个人/AI 伪造，第二账号的提交需真实队友完成或向老师确认处理方式，并如实填写分工。
