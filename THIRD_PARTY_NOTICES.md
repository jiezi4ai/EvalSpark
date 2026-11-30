# Third-Party Notices

This project is licensed under the **MIT License** (see `LICENSE`). It depends on, and in one
case adapts concepts from, third-party software. Full license texts are in each package's
distribution. Versions are pinned in `uv.lock`; the table below reflects what was inspected at
release time and is **not** a substitute for scanning your own resolved environment
(e.g. `uv run pip-licenses` / `licensecheck` / `uv pip audit`).

## Runtime dependencies (declared in `pyproject.toml`)

| Package | License | Notes |
| --- | --- | --- |
| [inspect-ai](https://github.com/UKGovernmentBEIS/inspect_ai) | MIT | Evaluation orchestration; writes `.eval` logs under `runs/` |
| [reasoning-gym](https://github.com/open-thought/reasoning-gym) | Apache-2.0 | Procedural Reasoning datasets + verifiers |
| [pydantic](https://github.com/pydantic/pydantic) | MIT | Validation |
| [pydantic-settings](https://github.com/pydantic/pydantic-settings) | MIT | `.env` / env settings |
| [PyYAML](https://github.com/yaml/pyyaml) | MIT | YAML profiles |
| [typer](https://github.com/fastapi/typer) | MIT | CLI |
| [rich](https://github.com/Textualize/rich) | MIT | Console output |
| [httpx](https://github.com/encode/httpx) | BSD-3-Clause | HTTP client / local speed proxy upstream |
| [openai](https://github.com/openai/openai-python) | Apache-2.0 | OpenAI-compatible client (direct dependency; used by Inspect AI) |

## Build / dev

| Package | License | Notes |
| --- | --- | --- |
| [hatchling](https://github.com/pypa/hatchling) | MIT | Build backend (`requires`, fetched at build time) |
| [pytest](https://github.com/pytest-dev/pytest) | MIT | Tests |
| [pytest-asyncio](https://github.com/pytest-dev/pytest-asyncio) | Apache-2.0 | Async tests |

## Coding sandbox image

`docker/coding-sandbox.Dockerfile` builds `python:3.12-slim` (Python base image, see
[python official image](https://hub.docker.com/_/python) licenses) and installs
[pytest](https://github.com/pytest-dev/pytest) (MIT, `pytest==8.3.5`). The generated sandbox
image is used only to execute untrusted, model-generated test code with no network; it is not
redistributed with this source.

## Contributor Covenant

`CODE_OF_CONDUCT.md` is adapted from [Contributor Covenant](https://www.contributor-covenant.org/)
2.1 (CC BY 4.0).

## Datasets

See [`datasets/README.md`](datasets/README.md). Project datasets are original / synthetic or
style-references, not verbatim copies. Reasoning content is procedurally generated at runtime by
`reasoning-gym` (Apache-2.0). `eval-pack refresh-data --hf-dataset …` downloads **upstream**
datasets (e.g. LiveCodeBench) from HuggingFace; **upstream license applies** and downloaded rows
are written to `datasets/refreshed/` (git-ignored) — review before redistributing.
