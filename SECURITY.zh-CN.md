# 安全政策

[English](SECURITY.md) | 简体中文

## 支持版本

本项目为 1.0 之前（`0.x`）。安全修复应用于 `main` 上的最新版本；旧 `0.x` tag 不维护。

| 版本 | 支持 |
| --- | --- |
| `main`（最新） | ✅ |
| `0.1.x` | ✅ |
| `< 0.1.0` | ❌ |

## 报告漏洞

**安全问题请勿开公开 issue 或 discussion。**

请私下报告到 **jiezi2004@gmail.com**，或使用 GitHub 私密漏洞报告（Security 页 “Report a vulnerability” →
https://github.com/jiezi4ai/EvalSpark/security/advisories/new ）。请包含：清晰描述与影响；复现步骤
（尽量最小化 PoC）；受影响版本/提交；环境（OS、Python、Docker、目标服务）。

我们力争 **72 小时内**确认，分诊后给出修复时间表。请在公开披露前给我们合理修复时间。乐意署名
举报人（可选择退出）。

## 密钥与数据处理（保证 + 不保证）

**保证（代码已核验）：**

- API key 从 `.env`/环境读取；**不**写入 `manifest.json`、`summary.json`、`timings.jsonl` 或项目日志；
  不打印 key；key 通过 `Authorization` 发往你的 OpenAI 兼容端点及你自己的 Prometheus `/metrics`，
  运行后还原。`runner.py` 仅在运行期设置 `OPENAI_API_KEY` 并还原。
- `.env`、`.env.local`、`.venv`、`runs/`、`logs/`、`*.eval`、caches、构建产物均被 git 忽略。
- 对**不可信、模型生成的代码**做 Coding 评测时，运行在加固 Docker 沙盒（`--network=none`、`--read-only`、
  `--cap-drop=ALL`、`no-new-privileges`、`--memory=512m`、`--cpus=1.0`、`--pids-limit=64`、`--user 1000:1000`、
  `noexec,nosuid` tmpfs、只读挂载、超时）。Docker 不可用时**失败关闭**，不静默回退到 host。
- 本地 speed proxy 与 `eval-pack view` 仅绑 **127.0.0.1**；proxy 向上游转发 `Authorization` 但不落盘。
- `resolve_safe_path` 防**相对路径**穿越；绝对路径按显式输入处理；数据集路径校验；Agent DB 断言限于 allow-list 表/列。

**不保证 / 你需自行处理：**

- `--allow-unsafe-local-exec` 是显式、**不推荐**的降级：Docker 不可用时，在临时目录用 host `pytest`
  运行模型生成代码，**无任何沙盒**。仅在可信、隔离、可丢弃主机使用。
- Inspect AI 在 `runs/<run_id>/inspect_logs/`（及任何 `logs/`）写 `.eval` 日志，含 **prompt、模型输出、
  metadata**。它们被忽略但 **分享前请自查/脱敏**；勿发布 `runs/`/`logs/`。
- `EVAL_PRIVATE_SEED` **不是凭据**。它会记入本地 `manifest.json`、`eval-pack doctor` 打印、
  `refresh-data` 打印、`.eval` 样本 metadata；默认 `20261127` 公开。请将你自己的 seed 不提交；
  保持 `runs/`/`logs/` 不发布。它是可复现/防污染控制，**非秘密**。
- 不能阻止**你**把凭据放进 base URL、提交它，或 `git add -f` 忽略文件。绝不提交 `.env`；任何曾提交过的 key 都应轮换。
- 本工具会向**你配置的** target/benchmark/judge 端点发送 prompt（可能是云）；`refresh-data --hf-dataset`
  联系 **HuggingFace**；`eval-pack doctor` 做只读 `GET /models` 探测。只发送你有权发送的数据。TLS 取决于你的端点。
- Writing Judge 会把**原始 prompt + 候选回复 + rubric** 发往你配置的 Judge 端点；不要用你不信任的 Judge。
- `eval-pack view` 在 `127.0.0.1` 提供本地日志；勿公开该端口。
- Docker 沙盒无网络，但生成代码仍可在限额内消耗 CPU/内存；请保持 Docker 更新。

## 范围

范围内：本仓库代码、默认值、文档、CI、数据集。范围外：你本地 LLM 服务的漏洞、Inspect AI 本身
（向上游报告）、Docker、你的 `.env`、第三方端点。上述已知限制不属于漏洞，但仍欢迎报告可升级路径。
