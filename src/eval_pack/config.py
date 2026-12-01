"""Configuration loader merging environment variables and YAML profiles."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class CodingSuiteConfig(BaseModel):
    """Settings for the isolated Coding benchmark suite."""

    enabled: bool = True
    limit: int = Field(default=20, ge=1)
    dataset_path: str = "datasets/coding_core.jsonl"
    sandbox_timeout_seconds: int = Field(default=20, ge=2, le=300)
    max_tokens: int | None = Field(default=None, ge=128, le=65536)


class ReasoningSuiteConfig(BaseModel):
    """Settings for the procedural Reasoning Gym benchmark suite."""

    enabled: bool = True
    per_task_limit: int = Field(default=4, ge=1)
    tasks: list[str] = Field(
        default_factory=lambda: [
            "knights_knaves",
            "propositional_logic",
            "zebra_puzzles",
            "shortest_path",
            "polynomial_equations",
            "countdown",
            "caesar_cipher",
        ]
    )
    max_tokens: int | None = Field(default=None, ge=128, le=65536)


class AgentSuiteConfig(BaseModel):
    """Settings for the local stateful Agent / Tool-Use benchmark suite."""

    enabled: bool = True
    limit: int = Field(default=16, ge=1)
    dataset_path: str = "datasets/agent_scenarios.jsonl"
    max_turns: int = Field(default=10, ge=1, le=30)
    max_tokens: int | None = Field(default=None, ge=128, le=65536)


class WritingSuiteConfig(BaseModel):
    """Settings for the bilingual Writing benchmark suite."""

    enabled: bool = True
    zh_limit: int = Field(default=6, ge=0)
    en_limit: int = Field(default=6, ge=0)
    zh_dataset_path: str = "datasets/writing_zh_core.jsonl"
    en_dataset_path: str = "datasets/writing_en_core.jsonl"
    slop_lexicon_path: str = "datasets/slop_lexicon.json"
    max_tokens: int | None = Field(default=None, ge=128, le=65536)


class SuitesConfig(BaseModel):
    """Container for all four benchmark suite configurations."""

    coding: CodingSuiteConfig = Field(default_factory=CodingSuiteConfig)
    reasoning: ReasoningSuiteConfig = Field(default_factory=ReasoningSuiteConfig)
    agent: AgentSuiteConfig = Field(default_factory=AgentSuiteConfig)
    writing: WritingSuiteConfig = Field(default_factory=WritingSuiteConfig)


class ProfileConfig(BaseModel):
    """YAML regression profile schema."""

    profile: str
    description: str = ""
    max_connections: int = Field(default=4, ge=1, le=64)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int | None = Field(default=None, ge=0)
    max_tokens: int = Field(default=4096, ge=128, le=65536)
    timeout_seconds: int = Field(default=180, ge=10, le=1800)
    regression_threshold: float = Field(default=-0.03, le=0.0, ge=-1.0)
    streaming: bool | None = None
    suites: SuitesConfig = Field(default_factory=SuitesConfig)


class EnvSettings(BaseSettings):
    """Environment-backed runtime endpoints and secrets.

    All endpoint URLs and API keys must come from `.env` or environment variables.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    target_base_url: str = ""
    target_api_key: str = ""
    target_model: str = ""

    benchmark_base_url: str = ""
    benchmark_api_key: str = ""
    benchmark_model: str = ""

    judge_base_url: str = ""
    judge_api_key: str = ""
    judge_model: str = ""

    # Optional llama-server tokenizer endpoint (e.g. http://127.0.0.1:8080/tokenize).
    # When empty, token metrics fall back to character-ratio estimates.
    eval_tokenizer_url: str = ""

    # Custom anti-contamination seed for procedural Reasoning + Coding variants.
    # NOTE: NOT an API key / credential. The default below is a PUBLIC placeholder
    # for reproducibility, not a secret. Set your own random integer and keep it
    # uncommitted; it is recorded in local run manifests/logs and shown
    # by `eval-pack doctor`. Determinism across your own runs is preserved.
    eval_private_seed: int = 20261127
    coding_sandbox_image: str = "eval-pack-coding-sandbox:latest"

    @field_validator(
        "target_base_url",
        "benchmark_base_url",
        "judge_base_url",
        "eval_tokenizer_url",
    )
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        return value.strip().rstrip("/")

    @field_validator("eval_private_seed", mode="before")
    @classmethod
    def _empty_seed_to_default(cls, value: Any) -> Any:
        """Treat an empty `EVAL_PRIVATE_SEED=` as 'use the built-in default'."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return 20261127
        return value

    @property
    def has_judge(self) -> bool:
        """Return True when an independent Judge endpoint is configured."""
        return bool(self.judge_base_url and self.judge_model)

    @property
    def has_target(self) -> bool:
        """Return True when the target local LLM endpoint is configured."""
        return bool(self.target_base_url and self.target_model)

    @property
    def has_benchmark(self) -> bool:
        """Return True when a benchmark reference LLM endpoint is configured."""
        return bool(self.benchmark_base_url and self.benchmark_model)

    @property
    def has_tokenizer(self) -> bool:
        """Return True when a local llama-server tokenizer endpoint is configured."""
        return bool(self.eval_tokenizer_url)

    def safe_fingerprint(self) -> dict[str, Any]:
        """Return non-sensitive metadata suitable for persisting in run manifests."""
        return {
            "target_model": self.target_model,
            "target_configured": self.has_target,
            "benchmark_model": self.benchmark_model if self.has_benchmark else None,
            "benchmark_configured": self.has_benchmark,
            "judge_model": self.judge_model if self.has_judge else None,
            "judge_mode": "llm_judge_plus_deterministic" if self.has_judge else "deterministic_only",
            "eval_tokenizer_url_configured": self.has_tokenizer,
            "eval_private_seed": self.eval_private_seed,
            "coding_sandbox_image": self.coding_sandbox_image,
        }


def get_project_root() -> Path:
    """Resolve the package project root directory."""
    return Path(__file__).resolve().parents[2]


def resolve_safe_path(base_dir: Path, relative_or_abs: str) -> Path:
    """Resolve a path and enforce that relative paths stay inside base_dir."""
    base_resolved = base_dir.resolve()
    candidate = Path(relative_or_abs)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (base_resolved / candidate).resolve()
        if resolved != base_resolved and not str(resolved).startswith(str(base_resolved) + "/"):
            raise ValueError(f"Path traversal detected outside project root: {relative_or_abs}")
    return resolved


def load_profile(profile_name_or_path: str, project_root: Path | None = None) -> ProfileConfig:
    """Load a YAML profile by short name (e.g., 'fast30') or explicit path."""
    root = project_root or get_project_root()
    candidate = Path(profile_name_or_path)
    if candidate.suffix in {".yaml", ".yml"} or "/" in profile_name_or_path:
        path = resolve_safe_path(root, profile_name_or_path)
    else:
        if not profile_name_or_path.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"Invalid profile name: {profile_name_or_path}")
        path = resolve_safe_path(root, f"configs/{profile_name_or_path}.yaml")

    if not path.is_file():
        raise FileNotFoundError(f"Profile file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return ProfileConfig.model_validate(raw)


def load_env_settings(env_file: Path | None = None) -> EnvSettings:
    """Load environment settings from the specified `.env` file or default root `.env`."""
    if env_file is not None:
        return EnvSettings(_env_file=env_file)
    default_env = get_project_root() / ".env"
    if default_env.is_file():
        return EnvSettings(_env_file=default_env)
    return EnvSettings()


def get_git_commit_short(cwd: Path | None = None) -> str:
    """Return short git commit hash if available, otherwise 'unknown'."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd or get_project_root()),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Unable to read git commit hash: %s", exc)
    return "unknown"
