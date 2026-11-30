"""Utilities for parsing thinking-model outputs and extracting structured answers."""

from __future__ import annotations

import re
from dataclasses import dataclass

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_OPEN_THINK_RE = re.compile(r"<think>(.*)$", re.DOTALL | re.IGNORECASE)
_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ParsedOutput:
    """Structured separation of reasoning trace and final user-facing content."""

    thinking_text: str
    final_text: str
    truncated_thinking: bool
    thinking_chars: int
    final_chars: int


def parse_thinking_output(raw_text: str, reasoning_content: str | None = None) -> ParsedOutput:
    """Separate `<think>...</think>` blocks or `reasoning_content` from final output.

    Also detects unclosed `<think>` tags caused by `max_tokens` truncation.
    """
    text = raw_text or ""
    thinking_parts: list[str] = []
    if reasoning_content:
        thinking_parts.append(reasoning_content.strip())

    closed_matches = _THINK_BLOCK_RE.findall(text)
    if closed_matches:
        thinking_parts.extend(chunk.strip() for chunk in closed_matches if chunk.strip())
    stripped = _THINK_BLOCK_RE.sub("", text)

    truncated = False
    open_match = _OPEN_THINK_RE.search(stripped)
    if open_match:
        truncated = True
        unclosed = open_match.group(1).strip()
        if unclosed:
            thinking_parts.append(unclosed)
        stripped = stripped[: open_match.start()]

    thinking_combined = "\n\n".join(thinking_parts).strip()
    final_clean = stripped.strip()
    if not truncated and thinking_combined and not final_clean:
        # Handle reasoning_content-only outputs truncated before the final answer block
        truncated = True
    return ParsedOutput(
        thinking_text=thinking_combined,
        final_text=final_clean,
        truncated_thinking=truncated,
        thinking_chars=len(thinking_combined),
        final_chars=len(final_clean),
    )


def _extract_last_boxed(text: str) -> str | None:
    """Extract content of the last LaTeX `\\boxed{...}` expression handling nested braces."""
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    cursor = idx + len(marker)
    depth = 1
    chars: list[str] = []
    while cursor < len(text) and depth > 0:
        ch = text[cursor]
        if ch == "{":
            depth += 1
            chars.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                chars.append(ch)
        else:
            chars.append(ch)
        cursor += 1
    if depth != 0:
        return None
    return "".join(chars).strip()


def extract_final_answer(raw_text: str, reasoning_content: str | None = None) -> tuple[str, ParsedOutput]:
    """Extract the final answer from `<answer>`, `\\boxed{}`, or the last non-empty line."""
    parsed = parse_thinking_output(raw_text, reasoning_content=reasoning_content)
    final = parsed.final_text
    if not final:
        return "", parsed

    tag_matches = _ANSWER_TAG_RE.findall(final)
    if tag_matches:
        return tag_matches[-1].strip(), parsed

    boxed = _extract_last_boxed(final)
    if boxed is not None:
        return boxed, parsed

    # Check common explicit prefix lines such as "Final Answer: 42"
    for line in reversed([ln.strip() for ln in final.splitlines() if ln.strip()]):
        lowered = line.lower()
        for prefix in ("final answer:", "answer:", "result:"):
            if lowered.startswith(prefix):
                return line[len(prefix) :].strip().strip("`"), parsed

    non_empty_lines = [ln.strip() for ln in final.splitlines() if ln.strip()]
    return (non_empty_lines[-1].strip("`") if non_empty_lines else ""), parsed


def extract_python_code(raw_text: str, reasoning_content: str | None = None) -> tuple[str, ParsedOutput]:
    """Extract Python source code from fenced blocks after stripping thinking traces."""
    parsed = parse_thinking_output(raw_text, reasoning_content=reasoning_content)
    final = parsed.final_text
    if not final:
        return "", parsed

    blocks = _CODE_BLOCK_RE.findall(final)
    if blocks:
        # Prefer the last substantial fenced block (models often put final fixed code last)
        for block in reversed(blocks):
            cleaned = block.strip()
            if cleaned:
                return cleaned, parsed

    return final, parsed
