"""Offline repetition heuristics for quick Inkling-2-Mini probes.

These helpers intentionally avoid model-specific behavior: they operate on the
already-decoded thinking/final text and on Agent message transcripts. They are
used by ``analyze_repetition.py`` and are covered by offline unit tests.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Iterable, Sequence

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase word/punctuation tokens; good enough for repetition detection."""
    return _TOKEN_RE.findall((text or "").lower())


def ngram_repeat_ratio(tokens: Sequence[str], n: int) -> float:
    """Fraction of n-gram positions that are not the first occurrence of that n-gram."""
    if n <= 0 or len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not grams:
        return 0.0
    return round(1.0 - len(set(grams)) / len(grams), 4)


def unique_ngram_ratio(tokens: Sequence[str], n: int) -> float:
    return round(1.0 - ngram_repeat_ratio(tokens, n), 4)


def _has_repeated_span(tokens: Sequence[str], length: int) -> bool:
    if length <= 0 or len(tokens) < length + 1:
        return False
    # Polynomial rolling hash, then exact verification on a hash match. This
    # keeps the 512-token search fast on ~8k-token thinking traces.
    base = 911382323
    mod = (1 << 61) - 1
    power = pow(base, length, mod)
    current = 0
    for token in tokens[:length]:
        current = (current * base + hash(token)) % mod
    seen: dict[int, int] = {current: 0}
    for i in range(1, len(tokens) - length + 1):
        current = (
            current * base
            - hash(tokens[i - 1]) * power
            + hash(tokens[i + length - 1])
        ) % mod
        previous = seen.get(current)
        if previous is not None and tokens[previous : previous + length] == tokens[i : i + length]:
            return True
        seen.setdefault(current, i)
    return False


def longest_repeated_span(tokens: Sequence[str], cap: int = 512) -> int:
    """Longest repeated contiguous token span, capped to keep runtime bounded.

    ``cap`` is both the upper search bound and the reported maximum, so a value
    equal to ``cap`` means "at least cap tokens repeated".
    """
    upper = min(cap, len(tokens) // 2)
    if upper <= 0:
        return 0
    if not _has_repeated_span(tokens, 1):
        return 0
    low, high = 1, upper
    while low < high:
        mid = (low + high + 1) // 2
        if _has_repeated_span(tokens, mid):
            low = mid
        else:
            high = mid - 1
    return low


def duplicate_line_ratio(text: str) -> float:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return 0.0
    counts = Counter(lines)
    duplicates = sum(count - 1 for count in counts.values() if count > 1)
    return round(duplicates / len(lines), 4)


def tail_unique_ngram_ratio(tokens: Sequence[str], n: int = 8, window: int = 256) -> float:
    if not tokens:
        return 1.0
    return unique_ngram_ratio(tokens[-window:], n)


_DEFAULT_BUDGET_MARKERS = ("enough thinking", "stop thinking now")


def budget_hit(
    thinking_tokens: int,
    thinking_text: str,
    budget: int = 4096,
    markers: Sequence[str] = _DEFAULT_BUDGET_MARKERS,
) -> bool:
    """Heuristic: thinking stopped at the budget, or an injected forcing message is present."""
    lowered = (thinking_text or "").lower()
    if any(marker.lower() in lowered for marker in markers if marker):
        return True
    return bool(budget > 0 and budget - 128 <= thinking_tokens <= budget + 256)


def text_metrics(text: str) -> dict[str, Any]:
    tokens = tokenize(text)
    return {
        "tokens": len(tokens),
        "unique_8gram_ratio": unique_ngram_ratio(tokens, 8),
        "unique_16gram_ratio": unique_ngram_ratio(tokens, 16),
        "repeat_8gram_ratio": ngram_repeat_ratio(tokens, 8),
        "longest_repeat_tokens": longest_repeated_span(tokens),
        "duplicate_line_ratio": duplicate_line_ratio(text),
        "tail_unique_8gram_ratio": tail_unique_ngram_ratio(tokens),
    }


def jaccard_8gram(a: str, b: str) -> float:
    left_tokens = tokenize(a)
    right_tokens = tokenize(b)
    left = {
        tuple(left_tokens[i : i + 8]) for i in range(max(0, len(left_tokens) - 7))
    }
    right = {
        tuple(right_tokens[i : i + 8]) for i in range(max(0, len(right_tokens) - 7))
    }
    if not left and not right:
        return 1.0 if left_tokens == right_tokens else 0.0
    if not left or not right:
        return 0.0
    return round(len(left & right) / len(left | right), 4)


def _canonical_tool_call(call: Any) -> str:
    function = getattr(call, "function", None) or getattr(call, "name", None) or "?"
    arguments = getattr(call, "arguments", None)
    if arguments is None:
        arguments = getattr(call, "input", None)
    try:
        rendered = json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
    except TypeError:
        rendered = str(arguments)
    return f"{function}:{rendered}"


def agent_transcript_metrics(messages: Iterable[Any]) -> dict[str, Any]:
    """Repetition metrics over an Agent message transcript.

    ``duplicate_tool_call_rate`` catches loops such as issuing the same
    ``apply_patch``/``get_order`` call twice. ``consecutive_assistant_similarity``
    catches paraphrased loops that dodge exact argument matching.
    """
    signatures: list[str] = []
    assistant_texts: list[str] = []
    for message in messages or []:
        if getattr(message, "role", None) != "assistant":
            continue
        content = getattr(message, "content", "")
        if isinstance(content, str) and content.strip():
            assistant_texts.append(content)
        for call in getattr(message, "tool_calls", None) or []:
            signatures.append(_canonical_tool_call(call))

    duplicate_calls = len(signatures) - len(set(signatures))
    similarities = [
        jaccard_8gram(assistant_texts[i - 1], assistant_texts[i])
        for i in range(1, len(assistant_texts))
    ]
    return {
        "tool_call_count": len(signatures),
        "duplicate_tool_calls": duplicate_calls,
        "duplicate_tool_call_rate": round(duplicate_calls / max(1, len(signatures)), 4),
        "max_consecutive_assistant_similarity": round(max(similarities), 4) if similarities else 0.0,
        "assistant_turn_count": len(assistant_texts),
    }
