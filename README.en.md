# local-llm-regression-pack

> Repository: **EvalSpark** — `https://github.com/jiezi4ai/EvalSpark.git`
> **简体中文: [README.md](README.md)** ｜ English

[![CI](https://github.com/jiezi4ai/EvalSpark/actions/workflows/ci.yml/badge.svg)](https://github.com/jiezi4ai/EvalSpark/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python >= 3.11](https://img.shields.io/badge/Python-%3E%3D3.11-blue.svg)

A **30-minute anti-contamination fast regression pack** for local LLM configuration, quantization
comparison, and inference tuning, orchestrated uniformly on **Inspect AI**.
CLI `eval-pack`; Python package `eval_pack`; distribution name `local-llm-regression-pack`.

> **License**: MIT (see [LICENSE](LICENSE)). Contributing: [CONTRIBUTING.md](CONTRIBUTING.md)
> ([中文](CONTRIBUTING.zh-CN.md)); Code of Conduct [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md);
> Security [SECURITY.md](SECURITY.md); Changelog [CHANGELOG.md](CHANGELOG.md); Third-party
> [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); Datasets [datasets/README.md](datasets/README.md).
> Contact: jiezi2004@gmail.com. **Never commit or publish real API keys, `.env`, `runs/`, `logs/`.**

## Core features

- **Four-dimension low-contamination coverage (`fast30`, 76 items by default, ~20–30 min)**:
  - **Coding (20)**: original multi-style algorithm/fix/parsing tasks + AST identifier semantic
    mutation + network-isolated Docker `pytest` sandbox execution.
  - **Reasoning (28)**: `reasoning-gym`, procedurally generated on the fly under your **custom
    `EVAL_PRIVATE_SEED`**, 7 logic/graph/algebra/cipher types, theoretically zero contamination,
    100% deterministic verification.
  - **Agent / Tool Use (16)**: local in-memory SQLite + KV/document stateful sandbox; **implicit
    state dependency, boundary refusal, multi-step side-effect detection, indirect prompt-injection
    defense**.
  - **Writing (12)**: WritingBench-style Chinese (6) + EQ-Bench-style English creative writing (6),
    deterministic **Slop Score (AI-cliché)**, format/length constraints, lexical diversity, optional
    decoupled Judge rubric scoring (graceful deterministic-only fallback). Datasets are
    **original / style-reference, not verbatim copies**.
- **Native thinking-model support**: parse `<think>...</think>` + `reasoning_content`, extract
  final answer/code block, report thinking-chain truncation rate (tune `max_tokens` / thinking budget).
- **Cross-run diff regression analysis**: compare any two runs (Q4 vs Q8, before/after tuning),
  per-dimension delta, latency change, per-item `PASS -> FAIL` list; `eval-pack view` Inspect AI
  local replay (`127.0.0.1` only).
- **Optional inference-speed & hardware telemetry**: local speed proxy (`timings.jsonl`),
  Prometheus `/metrics` scraping, AMD GPU sysfs; results + speed comparison vs benchmark model.

## Quickstart

### 1. Install & configure

Requires **Python ≥ 3.11** + [uv](https://docs.astral.sh/uv/); **Docker required for Coding scoring**
(or explicit downgrade, see Security).

> **Installation**: run from a source checkout (`git clone` + `uv sync`). The wheel does not bundle
> `datasets/`, `configs/`, or `docker/`, so `pip install` / `uvx` wheel installs are not
> self-contained runtimes.

```bash
git clone https://github.com/jiezi4ai/EvalSpark.git
cd EvalSpark
uv sync --extra dev
cp .env.example .env
```

Edit `.env` with your local OpenAI-compatible endpoint (vLLM / SGLang / Ollama / llama.cpp).
**`.env` is git-ignored; never commit it.**

```dotenv
TARGET_BASE_URL=http://localhost:8000/v1
TARGET_API_KEY=local-dummy
TARGET_MODEL=your-local-model-name

# Optional Benchmark reference model (compare accuracy + generation speed vs local Target)
# Leave empty to evaluate Target only; comparison covers results + speed, not local hardware/env
BENCHMARK_BASE_URL=
BENCHMARK_API_KEY=
BENCHMARK_MODEL=

# Optional decoupled Writing Judge (empty => deterministic-only writing metrics)
JUDGE_BASE_URL=
JUDGE_API_KEY=
JUDGE_MODEL=

# Custom anti-contamination seed (**NOT an API key**; default 20261127 is a PUBLIC placeholder;
# set your own random integer + keep it uncommitted; empty falls back to default; it is recorded in
# local runs + shown by eval-pack doctor; don't publish runs/logs; reproducibility + rotation, not secret)
EVAL_PRIVATE_SEED=20261127
```

### 2. Environment check + build Docker sandbox image

```bash
uv run eval-pack doctor --build-sandbox
```

### 3. Run regression

```bash
# 5-minute smoke (13 items)
uv run eval-pack run --profile smoke --tag baseline-smoke

# 30-minute default full regression (76 items)
uv run eval-pack run --profile fast30 --tag qwen3-32b-q4

# Single/multiple suites only
uv run eval-pack run --profile fast30 --only coding,agent --tag tool-template-v2

# Evaluate Target + Benchmark, auto results + generation-speed comparison
uv run eval-pack run --profile fast30 --tag qwen3-32b-q4 --with-benchmark

# One-off Benchmark archive for later local-tuning reuse
uv run eval-pack run --profile fast30 --tag ref-benchmark --role benchmark
```

### 4. Cross-version diff & replay

```bash
# Compare two runs (regression mode: non-PASS verdict => exit code 1; benchmark role => results+speed-only mode)
uv run eval-pack compare runs/<baseline_run_id> runs/<candidate_run_id> -o diff.md

# Force Benchmark mode (results + speed only)
uv run eval-pack compare runs/<benchmark_run_id> runs/<target_run_id> --benchmark -o bench_diff.md

# Inspect AI local replay (127.0.0.1 only)
uv run eval-pack view runs/<candidate_run_id>
```

### 5. Anti-contamination rotation & external pull

Rotate your **own** seed to avoid overfitting a fixed regression set (seed is not secret, but keep
it uncommitted; don't publish `runs/`/`logs/`):

```bash
# Rotate reasoning-gym seed + generate AST-mutated Coding set
uv run eval-pack refresh-data --seed 20261201 --mutate-coding --write-env

# Optional: pull post-cutoff HuggingFace rows (upstream license applies; output datasets/refreshed/, ignored)
uv run eval-pack refresh-data --seed 20261201 --hf-dataset livecodebench/code_generation_lite --hf-after 2025-10-01
```

## Security

- **Code sandbox isolation**: Coding runs **untrusted model-generated code** in Docker by default:
  `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, non-root
  (`1000:1000`), `noexec,nosuid` tmpfs, read-only mounts, memory/CPU/PID/timeout limits;
  **fails closed if Docker is unavailable; no silent host fallback**.
- **`--allow-unsafe-local-exec`**: explicit, **not recommended** downgrade; if Docker is unavailable,
  runs model-generated code with host `pytest` in a temp dir **without any sandbox**; trusted,
  isolated, disposable hosts only.
- **Credential safety**: endpoints + API keys come from `.env` / environment; **not written to
  `manifest.json`/logs/`timings.jsonl`, not printed**; keys sent via `Authorization` to your
  endpoints and restored; `.env`/`.env.local`/`.venv`/`runs/`/`logs/`/`*.eval`/caches/artifacts
  ignored; never commit `.env` or `git add -f`. Data goes to your configured target/benchmark/judge;
  `refresh-data --hf-dataset` contacts HuggingFace; Writing Judge receives original prompt +
  candidate + rubric.
- **`EVAL_PRIVATE_SEED` is NOT a credential**: custom anti-contamination seed; **default `20261127`
  is a public placeholder**; set your own random value + keep it uncommitted for anti-contamination;
  but it is recorded in local `manifest.json`/`.eval`, shown by `eval-pack doctor`/`refresh-data`;
  keep `runs/`/`logs/` unpublished; reproducibility + rotation, **not a secret**.
- **Run artifacts**: Inspect AI `.eval` logs (`runs/`, including `runs/<run_id>/inspect_logs/`;
  `logs/` is also ignored) contain prompts/model outputs/metadata; review before sharing;
  `eval-pack view` binds `127.0.0.1`.
- **Local replay bound**: `eval-pack view` defaults to `127.0.0.1`, not exposed externally.
- **Path safety**: `resolve_safe_path` blocks **relative** traversal (absolute paths are honored as
  explicit input); dataset paths validated; Agent DB assertions restricted to allow-listed
  tables/columns.
- See [SECURITY.md](SECURITY.md).

## Tests

```bash
uv run pytest -v
```

Tests are **offline + hermetic**: `tests/conftest.py` disables `.env`, clears sensitive env vars,
isolates CWD, disables CLI `load_env_settings`; no network, no real `.env`, no user config. CI runs
only `pytest`.

## Project layout

```
local-llm-regression-pack/   (repo name EvalSpark)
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

## Contributing / Security / License

- Contributing: [CONTRIBUTING.md](CONTRIBUTING.md) / [CONTRIBUTING.zh-CN.md](CONTRIBUTING.zh-CN.md)
- Code of Conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) / [CODE_OF_CONDUCT.zh-CN.md](CODE_OF_CONDUCT.zh-CN.md)
- Security: [SECURITY.md](SECURITY.md) / [SECURITY.zh-CN.md](SECURITY.zh-CN.md) (private report jiezi2004@gmail.com)
- License: **MIT** ([LICENSE](LICENSE)); third-party [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md);
  datasets [datasets/README.md](datasets/README.md)
