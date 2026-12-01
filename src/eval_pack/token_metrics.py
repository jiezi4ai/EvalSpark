"""Token counting and token / thinking efficiency metrics.

The module deliberately separates two concerns:

* :class:`TokenCounter` performs optional exact tokenisation against a local
  ``llama-server`` ``/tokenize`` endpoint.
* the pure helpers (``estimate_split``, ``resolve_token_split``,
  ``compute_token_efficiency``) turn Inspect sample data into the V2
  token-efficiency report fields.

All ratio helpers use ``max(1, denominator)`` and return ``None`` for
"per correct answer" metrics when there is no correct answer, so callers can
render missing values explicitly instead of silently reporting zero.
"""

from __future__ import annotations

import hashlib
import logging
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import httpx

logger = logging.getLogger(__name__)

TRUNCATING_STOP_REASONS = frozenset({"max_tokens", "model_length"})
TOKEN_COUNT_SOURCES = ("exact", "estimated", "provider")
TOKEN_SPLIT_SCOPES = (
    "single_turn",
    "all_turns",
    "last_turn",
    "last_turn_estimated",
)


@dataclass(frozen=True)
class TokenSplit:
    """Resolved thinking / final token split for one sample."""

    thinking_tokens: int
    final_tokens: int
    source: str
    scope: str


class TokenCounter:
    """Count text tokens through a llama-server ``POST /tokenize`` endpoint.

    A single instance is intended to be shared by all scorers in one run so
    that its SHA256 cache is reused across suites.  Failures are never fatal:
    ``count`` returns ``None`` and the caller falls back to character-ratio
    estimation.
    """

    def __init__(self, url: str | None, *, timeout_seconds: float = 30.0) -> None:
        self.url = (url or "").strip()
        self.timeout_seconds = float(timeout_seconds)
        self._cache: dict[str, int] = {}
        self.request_count = 0
        self.failure_count = 0
        self.cache_hits = 0
        self._warned_failure = False

    @property
    def enabled(self) -> bool:
        """Return True when a tokenizer endpoint is configured."""
        return bool(self.url)

    async def count(self, text: str | None) -> int | None:
        """Return the exact token count for ``text``, or ``None`` when unavailable."""
        if not self.enabled:
            return None

        content = text or ""
        if not content.strip():
            return 0

        cache_key = hashlib.sha256(content.encode("utf-8")).hexdigest()
        cached = self._cache.get(cache_key)
        if cached is not None:
            self.cache_hits += 1
            return cached

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(
                    self.url,
                    json={"content": content, "add_special": False},
                )
                response.raise_for_status()
                payload = response.json()
                tokens = payload.get("tokens")
                if not isinstance(tokens, list):
                    raise ValueError("tokenize response is missing a 'tokens' list")
                count = len(tokens)
        except Exception as exc:  # noqa: BLE001 - optional dependency on a local service
            self.failure_count += 1
            if not self._warned_failure:
                logger.warning(
                    "Tokenizer call failed (%s); falling back to estimated token counts.",
                    exc,
                )
                self._warned_failure = True
            else:
                logger.debug("Tokenizer call failed again: %s", exc)
            return None

        self.request_count += 1
        self._cache[cache_key] = count
        return count

    def stats(self) -> dict[str, int | bool]:
        """Return non-sensitive tokenizer counters for the run summary."""
        return {
            "enabled": self.enabled,
            "requests": self.request_count,
            "failures": self.failure_count,
            "cache_hits": self.cache_hits,
            "cache_entries": len(self._cache),
        }


def _non_negative_int(value: Any) -> int:
    """Coerce a value to a non-negative integer without raising on bad input."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return max(0, int(value))
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def estimate_split(
    thinking_chars: int,
    final_chars: int,
    total_tokens: int,
) -> tuple[int, int]:
    """Split ``total_tokens`` by the character ratio of thinking to final text."""
    total = _non_negative_int(total_tokens)
    thinking_chars = _non_negative_int(thinking_chars)
    final_chars = _non_negative_int(final_chars)

    if total == 0:
        return 0, 0
    char_total = thinking_chars + final_chars
    if char_total == 0:
        # No visible text to split; attribute the whole completion to the final answer.
        return 0, total

    thinking_tokens = round(total * thinking_chars / char_total)
    thinking_tokens = min(total, max(0, thinking_tokens))
    return thinking_tokens, total - thinking_tokens


def resolve_token_split(
    *,
    thinking_chars: int,
    final_chars: int,
    completion_tokens: int,
    reasoning_tokens: int | None = None,
    exact_thinking_tokens: int | None = None,
    exact_final_tokens: int | None = None,
    multi_turn: bool = False,
) -> TokenSplit:
    """Resolve one sample's token split using provider > exact > estimated priority."""
    completion = _non_negative_int(completion_tokens)

    # Provider-reported reasoning tokens are the most direct signal.  A value of
    # zero is treated as "not reported" because many providers populate the field
    # with 0 even when they do not expose a reasoning breakdown.
    if reasoning_tokens is not None and _non_negative_int(reasoning_tokens) > 0:
        thinking = _non_negative_int(reasoning_tokens)
        if completion > 0:
            thinking = min(thinking, completion)
        return TokenSplit(
            thinking_tokens=thinking,
            final_tokens=max(0, completion - thinking),
            source="provider",
            scope="all_turns" if multi_turn else "single_turn",
        )

    if exact_thinking_tokens is not None and exact_final_tokens is not None:
        return TokenSplit(
            thinking_tokens=_non_negative_int(exact_thinking_tokens),
            final_tokens=_non_negative_int(exact_final_tokens),
            source="exact",
            scope="last_turn" if multi_turn else "single_turn",
        )

    thinking, final = estimate_split(thinking_chars, final_chars, completion)
    return TokenSplit(
        thinking_tokens=thinking,
        final_tokens=final,
        source="estimated",
        scope="last_turn_estimated" if multi_turn else "single_turn",
    )


def is_truncated(truncated_thinking: bool, stop_reason: str | None) -> bool:
    """Return the strict V2 truncation flag."""
    return bool(truncated_thinking) or (stop_reason in TRUNCATING_STOP_REASONS)


def truncation_reason(
    truncated_thinking: bool,
    stop_reason: str | None,
) -> str | None:
    """Describe why a sample is considered truncated under the strict V2 rule."""
    stop_truncated = stop_reason in TRUNCATING_STOP_REASONS
    if truncated_thinking and stop_truncated:
        return "multiple"
    if truncated_thinking:
        return "unclosed_thinking"
    if stop_truncated:
        return str(stop_reason)
    return None


def _sample_passed(sample: Mapping[str, Any], pass_threshold: float) -> bool:
    """Prefer the precomputed ``passed`` flag; fall back to the score threshold."""
    passed = sample.get("passed")
    if isinstance(passed, bool):
        return passed
    try:
        return float(sample.get("score", 0.0) or 0.0) >= pass_threshold
    except (TypeError, ValueError):
        return False


def _distribution(counter: Counter[str], known: Sequence[str]) -> dict[str, int]:
    """Return a stable distribution dictionary with known keys present."""
    result = {key: int(counter.get(key, 0)) for key in known}
    for key, value in sorted(counter.items()):
        if key not in result:
            result[key] = int(value)
    return result


def compute_token_efficiency(
    samples: Iterable[Mapping[str, Any]],
    *,
    pass_threshold: float = 0.999,
) -> dict[str, Any]:
    """Aggregate token / thinking efficiency for a suite or an entire run.

    ``samples`` may contain the normalized per-sample dictionaries produced by
    ``summarize_eval_log``.  The function is pure so it can be unit-tested
    without Inspect AI.
    """
    sample_list = list(samples)
    sample_count = len(sample_list)

    total_output_tokens = 0
    total_thinking_tokens = 0
    total_final_tokens = 0
    truncated_count = 0
    truncated_wasted_tokens = 0
    correct_count = 0
    source_counter: Counter[str] = Counter()
    scope_counter: Counter[str] = Counter()

    for sample in sample_list:
        completion = _non_negative_int(sample.get("completion_tokens"))
        thinking = _non_negative_int(sample.get("thinking_tokens"))
        final = _non_negative_int(sample.get("final_tokens"))
        truncated = bool(sample.get("truncated"))

        total_output_tokens += completion
        total_thinking_tokens += thinking
        total_final_tokens += final
        if truncated:
            truncated_count += 1
            truncated_wasted_tokens += completion
        if _sample_passed(sample, pass_threshold):
            correct_count += 1

        source = str(sample.get("token_count_source") or "estimated")
        scope = str(sample.get("token_split_scope") or "single_turn")
        source_counter[source] += 1
        scope_counter[scope] += 1

    thinking_denominator = total_thinking_tokens + total_final_tokens
    per_correct_denominator = correct_count

    return {
        "sample_count": sample_count,
        "correct_count": correct_count,
        "total_output_tokens": total_output_tokens,
        "total_thinking_tokens": total_thinking_tokens,
        "total_final_tokens": total_final_tokens,
        "avg_thinking_tokens": (
            round(total_thinking_tokens / sample_count, 1) if sample_count else 0.0
        ),
        "thinking_ratio": round(
            total_thinking_tokens / max(1, thinking_denominator), 4
        ),
        "thinking_share_of_output": round(
            total_thinking_tokens / max(1, total_output_tokens), 4
        ),
        "truncated_count": truncated_count,
        "truncated_wasted_tokens": truncated_wasted_tokens,
        "wasted_token_ratio": round(
            truncated_wasted_tokens / max(1, total_output_tokens), 4
        ),
        "tokens_per_correct": (
            round(total_output_tokens / per_correct_denominator, 4)
            if per_correct_denominator
            else None
        ),
        "thinking_tokens_per_correct": (
            round(total_thinking_tokens / per_correct_denominator, 4)
            if per_correct_denominator
            else None
        ),
        "final_tokens_per_correct": (
            round(total_final_tokens / per_correct_denominator, 4)
            if per_correct_denominator
            else None
        ),
        "correct_per_1k_tokens": (
            round(correct_count / (total_output_tokens / 1000.0), 4)
            if total_output_tokens > 0
            else None
        ),
        "token_count_source": _distribution(source_counter, TOKEN_COUNT_SOURCES),
        "token_split_scope": _distribution(scope_counter, TOKEN_SPLIT_SCOPES),
    }
