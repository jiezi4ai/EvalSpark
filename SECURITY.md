# Security Policy

English | [简体中文](SECURITY.zh-CN.md)

## Supported versions

This project is pre-1.0 (`0.x`). Security fixes are applied to the latest release on `main`.
Older `0.x` tags are not maintained.

| Version | Supported |
| --- | --- |
| `main` (latest) | ✅ |
| `0.1.x` | ✅ |
| `< 0.1.0` | ❌ |

## Reporting a vulnerability

**Do not open a public issue or discussion for security problems.**

Please report privately to **jiezi2004@gmail.com**, or use GitHub's private vulnerability
reporting ("Report a vulnerability" on the Security tab →
https://github.com/jiezi4ai/EvalSpark/security/advisories/new ). Include:

- A clear description and impact
- Steps to reproduce (a minimal proof-of-concept if possible)
- Affected version / commit
- Your environment (OS, Python, Docker, target server)

We aim to acknowledge within **72 hours** and to provide a remediation timeline after triage.
Please give us reasonable time to fix before any public disclosure. We are happy to credit
reporters (opt-out available).

## Secrets & data handling (what this project guarantees + what it does not)

**Guarantees (verified in code):**

- API keys are read from `.env` / environment; they are **not** persisted to `manifest.json`,
  `summary.json`, `timings.jsonl`, or project logs; keys are not printed. Keys are passed to the
  OpenAI-compatible endpoint and to your own Prometheus `/metrics` via `Authorization`, and are
  restored after a run. `runner.py` sets `OPENAI_API_KEY` only for the run and restores it.
- `.env`, `.env.local`, `.venv`, `runs/`, `logs/`, `*.eval`, caches, build artifacts are git-ignored.
- Coding evaluation of **untrusted model-generated code** runs in a hardened Docker sandbox
  (`--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`,
  `--memory=512m`, `--cpus=1.0`, `--pids-limit=64`, `--user 1000:1000`, `noexec,nosuid` tmpfs,
  read-only mounts, timeouts). If Docker is unavailable it **fails closed**; it does not silently
  fall back to host execution.
- Local speed proxy and `eval-pack view` bind **127.0.0.1** only; proxy forwards `Authorization`
  to your upstream without persisting it.
- `resolve_safe_path` blocks **relative** path traversal; absolute paths are honored as explicit
  input. Dataset paths are validated; Agent DB assertions are restricted to allow-listed
  tables/columns.

**Not guaranteed / you must handle:**

- `--allow-unsafe-local-exec` is an explicit, **not recommended** downgrade: if Docker is
  unavailable it runs model-generated code with host `pytest` in a temp dir **without any sandbox**.
  Only use on trusted, isolated, disposable hosts.
- Inspect AI writes `.eval` logs under `runs/<run_id>/inspect_logs/` (and any `logs/`) containing
  **prompts, model outputs, and metadata**. These are git-ignored but **review/redact before
  sharing**; don't publish `runs/`/`logs/`.
- `EVAL_PRIVATE_SEED` is **not a credential**. It is recorded in local `manifest.json`, shown by
  `eval-pack doctor`, printed by `refresh-data`, and appears in `.eval` sample metadata; the default
  `20261127` is public. Keep your own seed uncommitted; keep `runs/`/`logs/` unpublished. It is a
  reproducibility/anti-contamination control, **not a secret**.
- Nothing prevents **you** from putting credentials in a base URL, committing them, or `git add -f`
  ignored files. Never commit `.env`; rotate any key that was ever committed.
- This tool sends prompts to **your configured** target/benchmark/judge endpoints (possibly cloud);
  `refresh-data --hf-dataset` contacts **HuggingFace**; `eval-pack doctor` does a read-only `GET /models`
  probe. Send only data you're allowed to. TLS depends on your endpoints.
- The Writing Judge sends the **original prompt + candidate response + rubric** to your configured
  Judge endpoint. Don't use a Judge you don't trust with that data.
- `eval-pack view` serves local logs on `127.0.0.1`; don't expose that port publicly.
- Sandboxed code has **no network** in Docker, but generated code can still consume CPU/memory within
  limits; keep Docker up to date.

## Scope

In scope: this repository's code, defaults, docs, CI, and datasets. Out of scope: vulnerabilities in
your local LLM servers, Inspect AI itself (report upstream), Docker, your `.env`, or third-party
endpoints. Known limitations above are not vulnerabilities; please still report ways to escalate them.
