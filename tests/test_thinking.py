"""Tests for thinking-chain parsing, truncation detection, and answer/code extraction."""

from eval_pack.thinking import (
    extract_final_answer,
    extract_python_code,
    parse_thinking_output,
)


def test_parse_closed_think_block() -> None:
    raw = "<think>Step 1: compute 6 * 7 = 42.</think>\n<answer>42</answer>"
    answer, parsed = extract_final_answer(raw)
    assert answer == "42"
    assert parsed.truncated_thinking is False
    assert "6 * 7 = 42" in parsed.thinking_text
    assert "<think>" not in parsed.final_text


def test_detect_truncated_unclosed_think_block() -> None:
    raw = "<think>Still reasoning when max_tokens was hit..."
    parsed = parse_thinking_output(raw)
    assert parsed.truncated_thinking is True
    assert parsed.final_text == ""
    assert parsed.thinking_chars > 0


def test_extract_nested_boxed_answer() -> None:
    raw = "Therefore the simplified fraction is \\boxed{\\frac{3}{4}}."
    answer, _ = extract_final_answer(raw)
    assert answer == "\\frac{3}{4}"


def test_extract_python_code_prefers_last_block_after_think() -> None:
    raw = (
        "<think>Draft:\n```python\ndef wrong(): pass\n```\nLet's fix it.</think>\n"
        "Here is the final implementation:\n"
        "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```\n"
    )
    code, parsed = extract_python_code(raw)
    assert "def add(a: int, b: int) -> int:" in code
    assert "wrong" not in code
    assert parsed.truncated_thinking is False
