"""Inspect AI benchmark tasks for Coding, Reasoning, Agent, and Writing suites."""

from __future__ import annotations

from typing import Any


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
