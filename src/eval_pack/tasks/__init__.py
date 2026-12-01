"""Inspect AI benchmark tasks for Coding, Reasoning, Agent, and Writing suites."""

from __future__ import annotations

from typing import Any

from eval_pack.thinking import ParsedOutput
from eval_pack.token_metrics import TokenCounter


def extract_state_text_and_reasoning(state: Any) -> tuple[str, str | None]:
    """Extract completion text and optional structured reasoning content from Inspect TaskState."""
    output = getattr(state, "output", None)
    if output is None:
        return "", None

    completion = getattr(output, "completion", "") or ""
    reasoning_parts: list[str] = []

    message = getattr(output, "message", None)
    content = getattr(message, "content", None) if message is not None else None
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            item_type = getattr(item, "type", None)
            if item_type == "reasoning":
                r_text = getattr(item, "reasoning", None) or getattr(item, "text", None)
                if r_text:
                    reasoning_parts.append(str(r_text))
            elif item_type == "text":
                t_text = getattr(item, "text", None)
                if t_text:
                    text_parts.append(str(t_text))
        if not completion and text_parts:
            completion = "\n".join(text_parts)

    reasoning_combined = "\n\n".join(reasoning_parts).strip() if reasoning_parts else None
    return completion, reasoning_combined


async def token_usage_metadata(
    token_counter: TokenCounter | None,
    parsed: ParsedOutput,
    *,
    scope: str,
) -> dict[str, Any]:
    """Return exact token metadata when the shared counter can count both parts."""
    if token_counter is None or not getattr(token_counter, "enabled", False):
        return {}

    thinking_tokens = await token_counter.count(parsed.thinking_text)
    final_tokens = await token_counter.count(parsed.final_text)
    if thinking_tokens is None or final_tokens is None:
        return {}

    return {
        "thinking_tokens": thinking_tokens,
        "final_tokens": final_tokens,
        "token_count_source": "exact",
        "token_split_scope": scope,
    }
