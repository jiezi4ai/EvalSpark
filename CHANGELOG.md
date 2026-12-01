# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Open-source readiness: `LICENSE` (MIT), `CONTRIBUTING` (en/zh-CN), `CODE_OF_CONDUCT` (en/zh-CN),
  `SECURITY` (en/zh-CN), `CHANGELOG`, `THIRD_PARTY_NOTICES`, `datasets/README`, CI (`pytest`),
  issue/PR templates; `pyproject` license/metadata/`[project.urls]`; English docs
  (`README.en.md` + English `CONTRIBUTING`/`CODE_OF_CONDUCT`/`SECURITY`).
- Hermetic tests: `tests/conftest.py` disables `.env`, clears sensitive env vars, isolates CWD,
  disables CLI `load_env_settings`; `EnvSettings(_env_file=None)`.
- `eval_private_seed` accepts empty `EVAL_PRIVATE_SEED=` and falls back to the built-in default.
- `run --context-length` registers the served context window with Inspect and prevents unknown local
  model names from being treated as frontier OpenAI models (which previously dropped `temperature`
  and rewrote `max_tokens`).
- Optional `seed` field in YAML profiles, forwarded to `GenerateConfig` for reproducible runs.
- Per-suite `max_tokens` budgets (global value remains a fallback), optional `EVAL_TOKENIZER_URL`
  exact token counting, strict `max_tokens`/`model_length` truncation flags, and per-suite/overall
  `token_efficiency` metrics in `summary.json`.
- Report layer: single-run "Token & Thinking Efficiency" table, strict vs legacy truncation columns,
  and budget-aware efficiency deltas in diffs (`budget_mismatch` when profiles differ).
- `eval/inkling2/resummarize.py` to recompute V2 summary fields from existing `.eval` logs into
  `summary.resummarized.json` without overwriting the original summary.
- Inkling-2 V2 and budget calibration profiles: `inkling2_eval_v2`, `inkling2_budget_b16`,
  `inkling2_budget_b24`, `inkling2_budget_b32`.

### Changed

- Writing judge default completion budget raised from 512 to 3072 tokens and made tolerant of
  thinking judges that return `reasoning_content` or no `content`; empty judge output now degrades to
  deterministic metrics with a warning instead of raising `KeyError`. Transient empty or non-JSON
  judge responses are retried up to 3 times with a slightly larger completion budget.
- Wording: `EVAL_PRIVATE_SEED` / `eval_private_seed` / `private_seed` is a **custom anti-contamination
  seed, not a credential**; built-in default `20261127` is public; `eval-pack doctor` row renamed
  "Private Seed" → "Custom Seed". No change to determinism or what is persisted locally.
- `.gitignore`: also ignore `*.eval`.
- Tests: neutralize `inkling2` → `test-model` in `tests/test_telemetry_and_proxy.py`.

### Fixed

- Docs: clarify that `resolve_safe_path` blocks **relative** traversal only; note that wheel installs
  are not self-contained (run from a source checkout); correct `.eval` log location; qualify the
  compare exit-code behavior to regression mode.
- Wording: seed should be kept **uncommitted**, not "private"; add a regression test for empty
  `EVAL_PRIVATE_SEED=`.
- `pyproject`: raise the hatchling build requirement to `>=1.27.0` for PEP 639 metadata and drop the
  redundant MIT license classifier.

### Security

- Documented `--allow-unsafe-local-exec`, Inspect `.eval` contents, seed persistence, `.env` handling
  in `SECURITY`; no secret persistence changes in code.

## [0.1.0] - 2026-11-27

### Added

- 30-minute anti-contamination regression pack on Inspect AI.
- Four suites: Coding (hardened Docker pytest sandbox + AST mutation), Reasoning
  (reasoning-gym, custom seed, 7 task types, `<answer>` + `<think>` handling), Agent/Tool-Use
  (in-memory SQLite + KV/doc sandbox, injection defenses, side-effect checks), Writing
  (deterministic Slop Score + constraints + diversity + optional decoupled Judge, en/zh).
- CLI `eval-pack`: `doctor`, `run`, `compare`, `refresh-data`, `view`; smoke/fast30/deep profiles.
- Cross-run `compare` diff + Inspect viewer; benchmark model role + results/speed comparison.
- Optional inference-speed proxy (`timings.jsonl`), Prometheus scraping, AMD GPU telemetry; safe manifest.
- `.env.example`, hardened `coding-sandbox.Dockerfile`, offline test suite.

[Unreleased]: https://github.com/jiezi4ai/EvalSpark/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/jiezi4ai/EvalSpark/releases/tag/v0.1.0
