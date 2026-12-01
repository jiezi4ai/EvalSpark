"""Tests for configuration loading, profile validation, and path/secret safety."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from eval_pack.config import (
    EnvSettings,
    get_project_root,
    load_profile,
    resolve_safe_path,
)


def test_load_builtin_profiles() -> None:
    root = get_project_root()
    smoke = load_profile("smoke", project_root=root)
    fast30 = load_profile("fast30", project_root=root)
    deep = load_profile("deep", project_root=root)

    assert smoke.profile == "smoke"
    assert fast30.profile == "fast30"
    assert deep.profile == "deep"
    assert fast30.suites.coding.limit == 20
    assert len(fast30.suites.reasoning.tasks) == 7
    assert fast30.suites.agent.limit == 16
    assert fast30.suites.writing.zh_limit == 6
    assert fast30.suites.writing.en_limit == 6


def test_env_settings_graceful_judge_fallback_and_safe_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "TARGET_BASE_URL",
        "TARGET_API_KEY",
        "TARGET_MODEL",
        "JUDGE_BASE_URL",
        "JUDGE_API_KEY",
        "JUDGE_MODEL",
        "EVAL_PRIVATE_SEED",
        "EVAL_TOKENIZER_URL",
    ):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "TARGET_BASE_URL=http://127.0.0.1:8000/v1/\n"
        "TARGET_API_KEY=super-secret-target-token\n"
        "TARGET_MODEL=qwen3-32b-q4\n"
        "JUDGE_BASE_URL=\n"
        "JUDGE_MODEL=\n"
        "EVAL_PRIVATE_SEED=123456\n",
        encoding="utf-8",
    )
    settings = EnvSettings(_env_file=env_file)
    assert settings.has_target is True
    assert settings.has_judge is False
    assert settings.target_base_url == "http://127.0.0.1:8000/v1"

    fp = settings.safe_fingerprint()
    assert fp["judge_mode"] == "deterministic_only"
    assert fp["eval_private_seed"] == 123456
    assert "super-secret-target-token" not in str(fp)


def test_env_settings_empty_seed_falls_back_to_default(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    for raw_line in ("EVAL_PRIVATE_SEED=\n", "EVAL_PRIVATE_SEED=   \n"):
        env_file.write_text(raw_line, encoding="utf-8")
        assert EnvSettings(_env_file=env_file).eval_private_seed == 20261127

    env_file.write_text("EVAL_PRIVATE_SEED=123456\n", encoding="utf-8")
    assert EnvSettings(_env_file=env_file).eval_private_seed == 123456


def test_resolve_safe_path_blocks_traversal(tmp_path: Path) -> None:
    safe_dir = tmp_path / "sandbox"
    safe_dir.mkdir()
    with pytest.raises(ValueError, match="Path traversal"):
        resolve_safe_path(safe_dir, "../etc/passwd")
    with pytest.raises(ValueError, match="Path traversal"):
        load_profile("../outside", project_root=safe_dir)
    with pytest.raises(ValueError, match="Invalid profile name"):
        load_profile("bad.name!", project_root=safe_dir)


def test_suite_max_tokens_override_and_validation(tmp_path: Path) -> None:
    profile_path = tmp_path / "budgets.yaml"
    profile_path.write_text(
        "profile: budgets\n"
        "max_tokens: 16384\n"
        "timeout_seconds: 900\n"
        "suites:\n"
        "  coding:\n"
        "    max_tokens: 32768\n"
        "  reasoning:\n"
        "    max_tokens: 16384\n"
        "  agent:\n"
        "    max_tokens: 12288\n"
        "  writing:\n"
        "    max_tokens: 16384\n",
        encoding="utf-8",
    )
    cfg = load_profile(str(profile_path), tmp_path)
    assert cfg.max_tokens == 16384
    assert cfg.timeout_seconds == 900
    assert cfg.suites.coding.max_tokens == 32768
    assert cfg.suites.reasoning.max_tokens == 16384
    assert cfg.suites.agent.max_tokens == 12288
    assert cfg.suites.writing.max_tokens == 16384

    invalid_path = tmp_path / "invalid.yaml"
    invalid_path.write_text(
        "profile: invalid\n"
        "max_tokens: 1024\n"
        "suites:\n"
        "  coding:\n"
        "    max_tokens: 64\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_profile(str(invalid_path), tmp_path)


def test_eval_tokenizer_url_is_loaded_and_trimmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EVAL_TOKENIZER_URL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "EVAL_TOKENIZER_URL=http://127.0.0.1:8080/tokenize/\n",
        encoding="utf-8",
    )
    settings = EnvSettings(_env_file=env_file)
    assert settings.eval_tokenizer_url == "http://127.0.0.1:8080/tokenize"
    assert settings.has_tokenizer is True
    assert settings.safe_fingerprint()["eval_tokenizer_url_configured"] is True

    empty_file = tmp_path / ".env.empty"
    empty_file.write_text("EVAL_TOKENIZER_URL=\n", encoding="utf-8")
    empty = EnvSettings(_env_file=empty_file)
    assert empty.eval_tokenizer_url == ""
    assert empty.has_tokenizer is False
    assert empty.safe_fingerprint()["eval_tokenizer_url_configured"] is False
