# Contributing to local-llm-regression-pack (EvalSpark)

English | [简体中文](CONTRIBUTING.zh-CN.md)

Thanks for your interest in contributing! This project is an **offline-first, anti-contamination
regression benchmark** for local LLMs built on [Inspect AI](https://inspect.aisi.org.uk/). The
community is expected to follow our [Code of Conduct](CODE_OF_CONDUCT.md). Contact:
**jiezi2004@gmail.com**.

## Ways to contribute

- Report bugs and request features via [Issues](https://github.com/jiezi4ai/EvalSpark/issues).
- Improve docs (`README.md` / `README.en.md`, guides). Docs changes are very welcome.
- Add or fix tests (must remain offline + hermetic).
- Contribute new or improved benchmark samples (see [Datasets](#datasets)).
- Harden the Coding/Agent sandboxes, anti-contamination, or telemetry.

Please open an issue first for larger changes to discuss scope. Security issues: see
[SECURITY.md](SECURITY.md), **do not** open public issues, and **never** paste real API keys,
base URLs with credentials, tokens, `.env`, `runs/`, or `logs/`.

## Development setup

```bash
# Requires Python >= 3.11 and uv. Docker is required only for Coding-suite scoring (or opt into --allow-unsafe-local-exec, NOT recommended).
git clone https://github.com/jiezi4ai/EvalSpark.git
cd EvalSpark
uv sync --extra dev

# No `.env` is needed to run the test suite (tests are hermetic).
uv run pytest -v
```

Optional local runtime smoke (requires your own local OpenAI-compatible endpoint):

```bash
cp .env.example .env   # edit TARGET_*; never commit .env
uv run eval-pack doctor --build-sandbox
uv run eval-pack run --profile smoke --tag dev
```

## Coding standards

- Match existing style (type hints, `from __future__ import annotations`, docstrings, `console.print` not `print`).
- Keep changes scoped. No drive-by reformatting.
- No `TODO/FIXME` left behind. No hardcoded secrets or private infra.
- Run `uv run pytest` before submitting. Do **not** make tests require network or a real `.env`.

## Tests

- The suite is **offline**; network/Docker are mocked or not required.
- `tests/conftest.py` makes tests hermetic: it disables `.env`, clears sensitive env vars, isolates CWD,
  and disables CLI `load_env_settings`. Add tests under `tests/`.
- Never weaken a security assertion (sandbox flags, no-secret-persistence, seed handling) just to make a test pass.
- If you find a test itself is wrong, fix it openly and explain why.

## Secrets & artifacts (hard rules)

- **Never commit** `.env`, `.env.local`, `.venv`, `__pycache__`, `.pytest_cache`, `dist/`, `build/`,
  `*.egg-info`, `runs/`, `logs/`, `datasets/refreshed/`, `*.eval`, or any API key/token/private key.
- `.env.example` contains **public placeholders only**; update it when adding config keys.
- `EVAL_PRIVATE_SEED` is **not a credential**. The default `20261127` is public; for anti-contamination
  set your own random integer and keep it uncommitted. It is recorded in local `manifest.json`/`.eval`
  logs and shown by `eval-pack doctor`; keep `runs/`/`logs/` unpublished. See `.env.example`.
- Inspect AI `.eval` logs (in `runs/`, ignored) contain prompts/model outputs/metadata; review before sharing.

## Datasets

- Keep datasets **original, synthetic, or properly licensed**. Preserve "风格参考 / style-reference"
  wording where relevant; do not copy from WritingBench / EQ-Bench / LiveCodeBench / etc. without license + attribution.
- Add provenance + license to [`datasets/README.md`](datasets/README.md) and `THIRD_PARTY_NOTICES.md`.
- `eval-pack refresh-data --hf-dataset …` pulls **upstream** data; upstream license still applies; output
  goes to `datasets/refreshed/` (ignored) — don't commit it without checking license.
- No PII, real customer data, or secrets in samples. Agent scenarios must remain clearly synthetic.

## Pull requests

- Branch off `main`; small, focused commits; descriptive messages (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `security:`).
- Fill in the PR template checklist. Update `CHANGELOG.md`.
- CI runs `uv sync --extra dev && uv run pytest` (offline). Green CI is required.

## License

By contributing, you agree your contributions are licensed under the project's
[MIT License](LICENSE). Dataset contributions must be compatible; add attribution in `THIRD_PARTY_NOTICES.md`.
