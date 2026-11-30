# local-llm-regression-pack

> 仓库 / Repository：**EvalSpark** — `https://github.com/jiezi4ai/EvalSpark.git`
> **English version: [README.en.md](README.en.md)** ｜ 简体中文

[![CI](https://github.com/jiezi4ai/EvalSpark/actions/workflows/ci.yml/badge.svg)](https://github.com/jiezi4ai/EvalSpark/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python >= 3.11](https://img.shields.io/badge/Python-%3E%3D3.11-blue.svg)

面向本地大模型配置、量化对比与推理调优的 **30 分钟防污染快速回归评测包**，基于 **Inspect AI** 统一编排。
命令行 `eval-pack`；Python 包 `eval_pack`；发行名 `local-llm-regression-pack`。

> **许可**：MIT（见 [LICENSE](LICENSE)）。贡献见 [CONTRIBUTING.zh-CN.md](CONTRIBUTING.zh-CN.md)（或
> [English](CONTRIBUTING.md)）；行为准则 [CODE_OF_CONDUCT.zh-CN.md](CODE_OF_CONDUCT.zh-CN.md)；安全
> [SECURITY.zh-CN.md](SECURITY.zh-CN.md)；变更 [CHANGELOG.md](CHANGELOG.md)；第三方声明
> [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)；数据集 [datasets/README.md](datasets/README.md)。
> 联系：jiezi2004@gmail.com。**请勿把真实 API key、`.env`、`runs/`、`logs/` 提交或公开。**

## 核心特性

- **四维低污染覆盖（`fast30` 默认 76 题，约 20~30 分钟）**：
  - **Coding（20 题）**：原创多题型算法/修复/解析任务 + AST 标识符语义变异 + 无网络隔离 Docker `pytest` 沙盒执行。
  - **Reasoning（28 题）**：基于 `reasoning-gym` 按**自定义 `EVAL_PRIVATE_SEED`** 现场程序化生成 7 类逻辑/图论/代数/密码题，理论上零污染且 100% 确定性校验。
  - **Agent / Tool Use（16 题）**：本地内存 SQLite + KV/文档有状态沙盒，涵盖**隐式状态依赖、边界拒调、多步副作用检测、间接提示词注入防御**四大场景。
  - **Writing（12 题）**：WritingBench 风格中文实用写作（6 题）+ EQ-Bench 风格英文创意写作（6 题），内置确定性 **Slop Score（AI 套话检测）**、格式字数约束、词汇多样性检测，并支持解耦配置独立 Judge 做 Rubric 评分（未配置时自动优雅降级）。数据集为**原创/风格参考，非逐字复制**。
- **原生兼容思考模型**：自动解析 `<think>...</think>` 与 `reasoning_content`，精准提取最终答案/代码块，并统计思考链截断率（便于调优 `max_tokens` 与 thinking budget）。
- **跨版本 Diff 回归分析**：一键对比任意两次运行（如 Q4 vs Q8、调参前后），输出维度 Delta、延迟变化与逐题 `PASS -> FAIL` 退化清单，同时支持 `eval-pack view` 启动 Inspect AI 本地可视化轨迹回放（仅 `127.0.0.1`）。
- **可选推理速度与硬件遥测**：本地 speed proxy（`timings.jsonl`）、Prometheus `/metrics` 抓取、AMD GPU sysfs 遥测；与基准模型对比结果与生成速度。

## 快速上手

### 1. 安装依赖与环境配置

需要 **Python ≥ 3.11** 与 [uv](https://docs.astral.sh/uv/)；**Coding 评分需要 Docker**（或显式降级，见安全说明）。

> **安装方式**：请从源码仓库运行（`git clone` + `uv sync`）。当前 wheel 不包含 `datasets/`、`configs/`、
> `docker/`，因此 `pip install` / `uvx` 的 wheel 不是自包含运行时。

```bash
git clone https://github.com/jiezi4ai/EvalSpark.git
cd EvalSpark
uv sync --extra dev
cp .env.example .env
```

编辑 `.env`，填入你的本地 OpenAI 兼容端点（如 vLLM / SGLang / Ollama / llama.cpp）。**`.env` 已被 git 忽略，绝不提交。**

```dotenv
TARGET_BASE_URL=http://localhost:8000/v1
TARGET_API_KEY=local-dummy
TARGET_MODEL=your-local-model-name

# 可选：基准参考模型（Benchmark LLM，用于与本地 Target 模型对比正确率与生成速度）
# 留空则仅评测 Target 模型；对比时仅比较任务结果与生成速度，不比较本地硬件/环境等指标
BENCHMARK_BASE_URL=
BENCHMARK_API_KEY=
BENCHMARK_MODEL=

# 可选：写作维度独立 Judge（留空则自动启用纯确定性写作指标）
JUDGE_BASE_URL=
JUDGE_API_KEY=
JUDGE_MODEL=

# 自定义防污染 seed（**不是 API key**；默认 20261127 为公开占位；建议自设随机整数、保持不提交；
# 留空回退默认；它会记入本地 runs 且 eval-pack doctor 打印，勿发布 runs/logs；用于复现+轮换，非秘密）
EVAL_PRIVATE_SEED=20261127
```

### 2. 环境自检与构建 Docker 沙盒镜像

```bash
uv run eval-pack doctor --build-sandbox
```

### 3. 运行回归测试

```bash
# 5 分钟快速冒烟（13 题）
uv run eval-pack run --profile smoke --tag baseline-smoke

# 30 分钟默认完整回归（76 题）
uv run eval-pack run --profile fast30 --tag qwen3-32b-q4

# 仅跑单个或多个维度调试
uv run eval-pack run --profile fast30 --only coding,agent --tag tool-template-v2

# 同时评测 Target 与 Benchmark 模型，并自动生成结果与生成速度对比报告
uv run eval-pack run --profile fast30 --tag qwen3-32b-q4 --with-benchmark

# 单独运行一次 Benchmark 模型存档，供后续多次本地调参对比复用
uv run eval-pack run --profile fast30 --tag ref-benchmark --role benchmark
```

### 4. 跨版本 Diff 对比与轨迹回放

```bash
# 对比两次运行（regression 模式下若发现超过阈值的退化，CLI 返回退出码 1；若任一方为 benchmark 角色，则自动进入仅对比结果与生成速度的 Benchmark 模式）
uv run eval-pack compare runs/<baseline_run_id> runs/<candidate_run_id> -o diff.md

# 也可显式指定 --benchmark 强制按 Benchmark 模式（仅结果与生成速度）对比任意两次运行
uv run eval-pack compare runs/<benchmark_run_id> runs/<target_run_id> --benchmark -o bench_diff.md

# 打开 Inspect AI 本地可视化回放（仅监听 127.0.0.1）
uv run eval-pack view runs/<candidate_run_id>
```

### 5. 防污染题库轮换与外部拉取

定期轮换你**自设**的种子，防止在调参过程中对固定回归集过拟合（seed 非秘密，但请保持不提交；勿发布 `runs/`/`logs/`）：

```bash
# 轮换 reasoning-gym seed 并生成 AST 标识符变异后的 Coding 题库
uv run eval-pack refresh-data --seed 20261201 --mutate-coding --write-env

# 可选：按截止日期拉取 HuggingFace 最新样本（上游许可另计，输出到 datasets/refreshed/，已忽略）
uv run eval-pack refresh-data --seed 20261201 --hf-dataset livecodebench/code_generation_lite --hf-after 2025-10-01
```

## 安全说明

- **代码沙盒隔离**：Coding 评测对**不可信模型生成代码**默认强制通过 Docker，并施加 `--network=none`、`--read-only`、`--cap-drop=ALL`、`--security-opt=no-new-privileges`、非 root 用户（`1000:1000`）、`noexec,nosuid` tmpfs、只读挂载与内存/CPU/PID/超时上限；**Docker 不可用时失败关闭，不静默回退 host**。
- **`--allow-unsafe-local-exec`**：显式、**不推荐**的降级；Docker 不可用时在临时目录用 host `pytest` 运行模型生成代码，**无任何沙盒**；仅在可信、隔离、可丢弃主机使用。
- **凭据安全**：所有端点与 API Key 均从 `.env`/环境变量读取，**绝不写入 `manifest.json`/日志/`timings.jsonl`、不打印**；key 经 `Authorization` 发往你配置的端点并还原；`.env`/`.env.local`/`.venv`/`runs/`/`logs/`/`*.eval`/caches/产物均被忽略。请确保 `.env` 永远不会被提交或 `git add -f`。本工具会向你配置的 target/benchmark/judge 发送数据；`refresh-data --hf-dataset` 联系 HuggingFace；Writing Judge 收到原始 prompt+候选回复+rubric。
- **`EVAL_PRIVATE_SEED` 不是凭据**：自定义防污染 seed；**默认 `20261127` 是公开占位**；自设随机值并保持不提交以获防污染效果；但它会记入本地 `manifest.json`/`.eval`、被 `eval-pack doctor`/`refresh-data` 打印；保持 `runs/`/`logs/` 不发布；用于复现+轮换，**非秘密**。
- **运行产物**：Inspect AI `.eval` 日志（`runs/`，含 `runs/<run_id>/inspect_logs/`；`logs/` 亦忽略）含 prompt/模型输出/metadata；分享前请自查；`eval-pack view` 仅绑 `127.0.0.1`。
- **本地可视化边界**：`eval-pack view` 默认仅绑定 `127.0.0.1`，不向外部网络暴露。
- **路径安全**：`resolve_safe_path` 防**相对路径**穿越；绝对路径按显式输入处理；数据集路径校验；Agent DB 断言限于 allow-list。
- 更多见 [SECURITY.zh-CN.md](SECURITY.zh-CN.md)。

## 运行单元测试

```bash
uv run pytest -v
```

测试**离线、hermetic**：`tests/conftest.py` 禁用 `.env`、清理敏感环境变量、隔离 CWD、禁用 CLI
`load_env_settings`，不依赖网络/真实 `.env`，也不读取你本机配置。CI 仅跑 `pytest`。

## 项目结构

```
local-llm-regression-pack/   (仓库名 EvalSpark)
├── src/eval_pack/
│   ├── cli.py            # eval-pack CLI: doctor / run / compare / refresh-data / view
│   ├── config.py         # EnvSettings(.env) + YAML profiles + safe_fingerprint + path safety
│   ├── runner.py         # Inspect AI orchestration, runs/ archiving, safe manifest, speed/GPU hooks
│   ├── report.py         # single-run + cross-run diff/benchmark markdown+json
│   ├── data_refresh.py   # anti-contamination: seed rotation, AST mutation, HF fetch
│   ├── thinking.py       # <think>/reasoning_content + <answer> + python extraction
│   ├── tasks/            # coding / reasoning / agent / writing
│   ├── sandbox/          # hardened Docker pytest executor (fail-closed; opt-in unsafe local)
│   └── telemetry/        # local speed proxy, Prometheus scraper, AMD GPU telemetry
├── datasets/             # tracked original/synthetic datasets + README; refreshed/ ignored
├── configs/              # smoke / fast30 / deep YAML profiles
├── docker/               # coding-sandbox.Dockerfile
├── tests/                # offline hermetic suite + conftest
├── .env.example          # public placeholders only; copy to .env (ignored)
├── .github/              # CI (pytest) + issue/PR templates
├── LICENSE  CONTRIBUTING*  CODE_OF_CONDUCT*  SECURITY*  CHANGELOG.md
└── THIRD_PARTY_NOTICES.md  pyproject.toml  uv.lock  .gitignore
```

## 贡献 / 安全 / 许可

- 贡献：[CONTRIBUTING.zh-CN.md](CONTRIBUTING.zh-CN.md) / [CONTRIBUTING.md](CONTRIBUTING.md)
- 行为准则：[CODE_OF_CONDUCT.zh-CN.md](CODE_OF_CONDUCT.zh-CN.md) / [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- 安全政策：[SECURITY.zh-CN.md](SECURITY.zh-CN.md) / [SECURITY.md](SECURITY.md)（私密报告 jiezi2004@gmail.com）
- 许可：**MIT**（[LICENSE](LICENSE)）；第三方声明 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)；数据集 [datasets/README.md](datasets/README.md)
