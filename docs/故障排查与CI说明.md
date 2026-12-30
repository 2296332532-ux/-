# 故障排查与 CI 说明（含 2026-12-28 首次 Actions 失败复盘）

## 1. 先看结论

本地 Windows（Anaconda Python 3.14）`pytest -q` 一直通过，不代表 Ubuntu/Python 3.12 干净环境一定通过。项目已在 `requirements.txt` 补齐测试依赖，并用 `.gitattributes` 统一 LF 后，GitHub Actions 的 `tests` 工作流第二次运行已成功：pytest → 报告数字一致性 → 本地 HTTP 冒烟三步全绿。

## 2. 第一次 CI 失败复盘（真实发生）

第一次 push 新加的 `.github/workflows/tests.yml` 后，QQ 邮箱收到 GitHub 的“测试工作流运行/所有工作都失败了”通知，运行耗时26秒。下载 job 日志确认：**2 failed, 30 passed, 17 errors**。不是作业功能在本地坏了，而是两个环境可移植性问题：

| 现象 | 根因 | 修复 |
|---|---|---|
| 17个 API 测试 setup 报 `RuntimeError: The starlette.testclient module requires the httpx2 package to be installed` | `fastapi.testclient` 依赖 Starlette 的 `TestClient`，需要 HTTP 客户端 `httpx`；本机 Anaconda 环境恰好已装 `httpx 0.28.1`，但 `requirements.txt` 没声明。CI 安装最新 FastAPI/Starlette 后没有 httpx | `requirements.txt` 增加 `httpx>=0.28`（`f37f2da`） |
| `test_dataset_shapes_hashes_and_audit_are_consistent`、`test_gen_data_default_seed_reproduces_exact_csv_bytes` 失败，users.csv 哈希不一致 | Windows 工作区 CSV 是 CRLF(11202 bytes, 993e92…)，Git blob / Linux checkout 是 LF(10881 bytes, 4fcd10…)；原 `data_audit.json` 记的是 Windows CRLF 文件哈希，Linux CI 比不过；`csv.DictWriter` 默认还会写 `\r\n` | 新增 `.gitattributes`：`* text=auto eol=lf`（PNG二进制）；`gen_data.py` 的 CSV `lineterminator="\n"`；工作区数据规范为 LF；重跑 `data_audit.py` 更新字节数/SHA-256（`02de35c`）。**数据单元格内容一字未改**，只统一行尾 |

验证方式：修复提交推送后，GitHub Actions 新运行成功；本地 `pytest -q` **53 passed**（再新增 UI/统计/探索位测试后），20项数字一致性检查通过，12项HTTP冒烟通过。

> 说明：Windows 上若从旧 checkout 直接覆盖更新，工作区文件可能暂时仍是 CRLF；`.gitattributes` 生效后重新 checkout（或删除工作区副本后 `git checkout -- data/`）即可得到 LF。可用 `git ls-files --eol -- data/users.csv` 查看（应为 `i/lf w/lf`）。

## 3. 日常自查命令（按顺序）

```powershell
cd C:\Users\22963\Desktop\ai大实验\campus_llm_app
python -m pip install -r requirements.txt     # 含 pytest / httpx；建议虚拟环境或Anaconda
python -m pytest -q                            # 53 passed，约12秒
python scripts\verify_report_numbers.py        # 20项摘要数字 ↔ 原始输出
python scripts\smoke_http.py                   # 真实本地 Uvicorn 12项HTTP冒烟
python scripts\run_all_experiments.py          # 约2分钟，全离线、不调用真实API
```

如改了 `data/` 下 CSV（正常不该改），必须重跑 `python scripts/data_audit.py` 更新哈希，并让 `tests/test_data_integrity.py` 通过；**不要为了让哈希过而改测试或改数据内容**。

## 4. 常见故障

### 4.1 页面/接口起不来或端口被占用
- `python app/main.py` → <http://127.0.0.1:8000>；若 8000 被占用，先停旧进程：`netstat -ano | findstr :8000` 找到 PID 后在任务管理器结束，或 `python -m uvicorn app.main:app --port 8001` 换端口（在项目根运行）。
- 页面旧缓存按 `Ctrl+F5`；接口是否带新字段先看 `/api/health`、`/api/stats` 或 `/docs`。
- 默认 mock 后端，无需联网/API key；出现 `offline_fallback/degraded=true` 是预期降级行为，不是进程崩了。

### 4.2 测试报找不到 httpx / httpx2
执行 `python -m pip install -r requirements.txt`；错误文案会建议 `pip install httpx2`，但当前 Starlette 同时支持回退 `httpx`，本仓库已声明并实测 `httpx>=0.28` 可工作。不要把它误判为业务代码失败。

### 4.3 数据哈希/固定种子测试失败
先看 `git ls-files --eol -- data/*.csv` 是否 `i/lf w/lf`。若工作区为 CRLF 或文件被修改，先 `git status -- data` 确认；正常更新可 `git restore -- data` 按 LF 重新检出。不要修改 `reports/data_audit.json` 手工凑值；用 `python scripts/data_audit.py` 重生成。若 `is_weekend` 口径让你疑惑：原生成器就是 `hour>=18`，代表晚间，不是周末，见 `docs/数据字典.md`。

### 4.4 Git 推送短时报错 `Failed to connect to github.com:443` / `Connection was reset`
多为网络/DNS/线路瞬时波动（当日本机 GitHub 直连时好时坏，同一提交重试后成功）；和项目代码无关。重试 `git push origin main`；成功后用 `git ls-remote origin refs/heads/main` 与 `git rev-parse HEAD` 对照。仓库为私有，未登录浏览器访问 404 正常。凭据由本机 Git Credential Manager 管理，不要把 token 写进命令历史/文档。

### 4.5 真实 DeepSeek 评估超时/失败
- 只有 `scripts/exp3_real_llm_eval.py` 会调用真实 API；`run_all_experiments.py` 与正常 pytest 完全离线。
- 需要临时环境变量 `LLM_BACKEND=deepseek`、`LLM_MODEL=deepseek-chat`、`LLM_API_KEY`；不要提交 key。
- 模型/网络全挂时客户端走 `offline_fallback` 并标 degraded；真实200条成功后 `source` 全 deepseek、0降级。本次已保存原始输出，离线可直接回放/审计，不必重新花钱。

### 4.6 GitHub Actions 再红怎么办
在 GitHub 仓库 Actions → 最新 `tests` 运行 → 点失败 job 看步骤日志；本机先跑上面顺序的命令。常见原因仍是依赖漂移（requirements 为下限非锁定）或跨平台换行/路径。CI 使用 Ubuntu/Python3.12；若要更严格复现可把依赖版本锁到实测版本（本地：fastapi0.168.1/starlette1.10.0/httpx0.28.1/uvicorn0.40.0/numpy2.4.6/pytest9.0.3）。工作流位于 `.github/workflows/tests.yml`，PR 与 main push 触发。

## 5. 本次相关提交（用于复盘）

```text
f37f2da fix(deps): declare httpx required by FastAPI TestClient in CI
02de35c fix(data): generate LF CSVs and make audit hashes platform-independent
```

CI 成功后继续新增的提交见 `git log --oneline`（UI导出按钮、审计统计、探索位测试、本文档等）。本文件不是把失败藏起来，而是保留真实失败 → 根因 → 修复 → 复验的链路，答辩时可如实说明。
