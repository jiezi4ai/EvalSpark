# Datasets

All tracked datasets in this directory are **original, synthetic, or style-reference** material
for offline anti-contamination evaluation. They are licensed under the project's **MIT License**
(`../LICENSE`) unless noted. No PII, real customer data, secrets, or API keys.

| File | Suite | Provenance | License | Notes |
| --- | --- | --- | --- | --- |
| `coding_core.jsonl` | Coding | Original tasks authored for this project | MIT | `prompt`, `entry_point`, `starter_code`, `reference_solution`, `tests`; `tests` run in Docker; also serve as base for AST identifier mutation |
| `agent_scenarios.jsonl` | Agent | Synthetic scenarios authored for this project | MIT | `seed_state`, `expectations`; fictional `U…`/`O…` ids; includes indirect-prompt-injection cases; sandbox is in-memory SQLite + KV, not real systems |
| `writing_zh_core.jsonl` | Writing (zh) | Original, **WritingBench-style** ("WritingBench 风格") | MIT | `prompt`, `constraints`, `rubric`; **style reference, not copied** from WritingBench |
| `writing_en_core.jsonl` | Writing (en) | Original, **EQ-Bench-style** ("EQ-Bench 风格") creative writing | MIT | `prompt`, `constraints`, `rubric`; **style reference, not copied** from EQ-Bench |
| `slop_lexicon.json` | Writing (Slop Score) | Original curated anti-cliché lists (en + zh) | MIT | deterministic AI-filler detection; not exhaustive |

## Not shipped here

- **Reasoning** tasks are generated at runtime by `reasoning-gym` (Apache-2.0) with your
  `EVAL_PRIVATE_SEED`; nothing is vendored. `EVAL_PRIVATE_SEED` is **not a secret**; the default
  `20261127` is public.
- `datasets/refreshed/` — output of `eval-pack refresh-data` (AST-mutated coding + **upstream
  HuggingFace** rows). **git-ignored**; not part of this repo. If `--hf-dataset` is used
  (e.g. `livecodebench/code_generation_lite`), **upstream license applies**; check before
  redistributing. See `../THIRD_PARTY_NOTICES.md`.

## Anti-contamination

- Coding items can be renamed (AST identifier mutation) via `eval-pack refresh-data --mutate-coding`.
- Reasoning is procedural; rotate `EVAL_PRIVATE_SEED` (`eval-pack refresh-data --seed … [--write-env]`).
- Keep your own seed uncommitted; keep `runs/`/`logs/` unpublished. See `../SECURITY.md`.

## Contributing datasets

Add samples via PR. Requirements: original or properly licensed; no PII/secrets; clearly synthetic
where applicable; preserve "WritingBench-style / EQ-Bench-style" (not verbatim) wording; update
this table + `../THIRD_PARTY_NOTICES.md`; `uv run pytest` stays green offline. See `../CONTRIBUTING.md`.
