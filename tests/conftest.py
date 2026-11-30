"""Hermetic test fixtures: isolate tests from local `.env`, user env vars, and real network config.

These tests must NOT read a developer's real `.env` or ambient environment, and must NOT
make real network calls. CWD is moved to a temp dir and `.env` files are disabled.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from eval_pack.config import EnvSettings

# Ambient env vars that could otherwise leak a developer's real endpoints/keys into tests.
_SENSITIVE_ENV_KEYS = (
    "TARGET_BASE_URL",
    "TARGET_API_KEY",
    "TARGET_MODEL",
    "BENCHMARK_BASE_URL",
    "BENCHMARK_API_KEY",
    "BENCHMARK_MODEL",
    "JUDGE_BASE_URL",
    "JUDGE_API_KEY",
    "JUDGE_MODEL",
    "EVAL_PRIVATE_SEED",
    "CODING_SANDBOX_IMAGE",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
)


def _hermetic_env_settings(env_file: object = None) -> EnvSettings:
    """Construct EnvSettings with `.env` file loading disabled."""
    return EnvSettings(_env_file=None)


@pytest.fixture(autouse=True)
def _hermetic_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Move CWD to a temp dir, clear sensitive env vars, and disable `.env` reading."""
    monkeypatch.chdir(tmp_path)
    for key in _SENSITIVE_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)

    # Prevent CLI `load_env_settings()` from reading the project-root `.env`.
    monkeypatch.setattr(
        "eval_pack.cli.load_env_settings",
        _hermetic_env_settings,
        raising=False,
    )
