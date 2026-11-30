# 贡献指南：local-llm-regression-pack（EvalSpark）

[English](CONTRIBUTING.md) | 简体中文

感谢你有兴趣贡献！本项目是基于 [Inspect AI](https://inspect.aisi.org.uk/) 的**离线优先、防污染**
本地大模型回归评测包。社区需遵守我们的[行为准则](CODE_OF_CONDUCT.zh-CN.md)。联系方式：
**jiezi2004@gmail.com**。

## 贡献方式

- 通过 [Issues](https://github.com/jiezi4ai/EvalSpark/issues) 报告 Bug、提出功能建议。
- 改进文档（`README.md` / `README.en.md` 等）。
- 增加/修复测试（必须保持离线、hermetic）。
- 贡献新的或更好的评测样本（见下“数据集”）。
- 加固 Coding/Agent 沙盒、防污染或遥测。

较大的改动请先开 issue 讨论范围。安全问题见 [SECURITY.zh-CN.md](SECURITY.zh-CN.md)，**不要**开公开
issue，**绝不要**粘贴真实 API key、含凭据的 base URL、token、`.env`、`runs/` 或 `logs/`。

## 开发环境

```bash
# 需要 Python >= 3.11 与 uv。仅 Coding 评分需要 Docker（或显式 --allow-unsafe-local-exec，不推荐）。
git clone https://github.com/jiezi4ai/EvalSpark.git
cd EvalSpark
uv sync --extra dev

# 跑测试不需要 `.env`（测试 hermetic）。
uv run pytest -v
```

可选本地冒烟（需要你自己的本地 OpenAI 兼容端点）：

```bash
cp .env.example .env   # 编辑 TARGET_*；绝不提交 .env
uv run eval-pack doctor --build-sandbox
uv run eval-pack run --profile smoke --tag dev
```

## 代码规范

- 与现有风格一致（类型标注、`from __future__ import annotations`、docstring、用 `console.print` 而非 `print`）。
- 改动聚焦，不做无关重排。不留 `TODO/FIXME`。不硬编码密钥或私有基础设施。
- 提交前 `uv run pytest`。**不要**让测试依赖网络或真实 `.env`。

## 测试

- 套件**离线**；网络/Docker 被 mock 或不需要。
- `tests/conftest.py` 保证 hermetic：禁用 `.env`、清理敏感环境变量、隔离 CWD、禁用 CLI `load_env_settings`。
  在 `tests/` 下加测试。不要因为测试而削弱安全断言（沙盒参数、不落盘密钥、seed 处理）。发现测试本身有误，公开修正并说明。

## 密钥与产物（硬性规则）

- **绝不提交** `.env`、`.env.local`、`.venv`、`__pycache__`、`.pytest_cache`、`dist/`、`build/`、`*.egg-info`、
  `runs/`、`logs/`、`datasets/refreshed/`、`*.eval`，或任何 API key/token/私钥。
- `.env.example` 仅含**公开占位**；新增配置项时同步更新。
- `EVAL_PRIVATE_SEED` **不是凭据**。默认 `20261127` 是公开值；为防污染请自设随机整数并保持不提交；
  它会被记入本地 `manifest.json`/`.eval` 日志、`eval-pack doctor` 打印；保持 `runs/`/`logs/` 不发布。见 `.env.example`。
- Inspect AI `.eval` 日志（在 `runs/`，已忽略）含 prompt/模型输出/metadata；分享前请自查。

## 数据集

- 保持**原创、合成或有许可**。保留“风格参考”措辞；未取得许可+署名前不要复制 WritingBench / EQ-Bench /
  LiveCodeBench 等。来源与授权写入 [`datasets/README.md`](datasets/README.md) 与 `THIRD_PARTY_NOTICES.md`。
- `eval-pack refresh-data --hf-dataset …` 拉取**上游**数据，上游授权仍适用；输出到 `datasets/refreshed/`（已忽略），
  未核对许可前不要提交。样本不得含 PII、真实客户数据或密钥；Agent 场景必须是明确合成的。

## Pull Request

- 从 `main` 拉分支；小而聚焦的提交；清晰信息（`feat:`/`fix:`/`docs:`/`test:`/`chore:`/`security:`）。
- 填写 PR 模板清单。更新 `CHANGELOG.md`。CI 跑 `uv sync --extra dev && uv run pytest`（离线），需绿。

## 许可

贡献即表示你的贡献以项目的 [MIT 许可](LICENSE) 授权。数据集贡献必须兼容；在 `THIRD_PARTY_NOTICES.md` 署名。
