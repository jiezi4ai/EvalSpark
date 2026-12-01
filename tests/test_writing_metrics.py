"""Tests for bilingual writing deterministic metrics and decoupled Judge JSON parsing."""

import pytest

from eval_pack.tasks import writing as writing_module
from eval_pack.tasks.writing import (
    call_writing_judge,
    compute_diversity_score,
    compute_slop_metrics,
    evaluate_writing_constraints,
    load_slop_lexicon,
    load_writing_samples,
    parse_judge_json,
)


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self.payload


class _FakeClient:
    def __init__(self, payloads: list[dict]) -> None:
        self.payloads = payloads
        self.requests: list[dict] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, url: str, headers: dict, json: dict) -> _FakeResponse:
        self.requests.append(json)
        return _FakeResponse(self.payloads.pop(0))


def _judge_payload(content: str, finish_reason: str = "stop") -> dict:
    return {
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content},
            }
        ]
    }


async def test_writing_judge_retries_empty_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(
        [
            _judge_payload("", finish_reason="length"),
            _judge_payload(
                '{"scores": [8, 9], "overall": 8.5, "rationale": "Good."}'
            ),
        ]
    )

    monkeypatch.setattr(
        writing_module.httpx, "AsyncClient", lambda **kwargs: client
    )

    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(writing_module.asyncio, "sleep", _no_sleep)

    result = await call_writing_judge(
        prompt="Write a paragraph.",
        response_text="A clean paragraph.",
        rubric=["Clarity", "Accuracy"],
        judge_base_url="https://judge.example/v1",
        judge_model="judge-model",
        judge_api_key="dummy",
        max_attempts=3,
    )

    assert result is not None
    assert result[0] == 0.85
    assert len(client.requests) == 2
    assert client.requests[1]["max_tokens"] > client.requests[0]["max_tokens"]


async def test_writing_judge_gives_up_after_max_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(
        [
            _judge_payload("", finish_reason="length"),
            _judge_payload("", finish_reason="length"),
            _judge_payload("", finish_reason="length"),
        ]
    )

    monkeypatch.setattr(
        writing_module.httpx, "AsyncClient", lambda **kwargs: client
    )

    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(writing_module.asyncio, "sleep", _no_sleep)

    result = await call_writing_judge(
        prompt="Write a paragraph.",
        response_text="A clean paragraph.",
        rubric=["Clarity"],
        judge_base_url="https://judge.example/v1",
        judge_model="judge-model",
        judge_api_key="dummy",
        max_attempts=3,
    )

    assert result is None
    assert len(client.requests) == 3


def test_load_bilingual_writing_samples() -> None:
    samples = load_writing_samples(
        zh_dataset_path="datasets/writing_zh_core.jsonl",
        en_dataset_path="datasets/writing_en_core.jsonl",
        zh_limit=6,
        en_limit=6,
    )
    assert len(samples) == 12
    langs = [s.metadata["language"] for s in samples if s.metadata]
    assert langs.count("zh") == 6
    assert langs.count("en") == 6


def test_slop_score_penalizes_ai_cliches() -> None:
    lexicon = load_slop_lexicon("datasets/slop_lexicon.json")

    clean_en = (
        "The fluorescent tube flickered above washer four. Mara folded the blue towel twice "
        "and placed the brass key on the metal bench without looking at her brother."
    )
    sloppy_en = (
        "In conclusion, it is worth noting that we must delve into the multifaceted tapestry "
        "of this game-changer, a testament to an ever-evolving beacon of unspoken understanding."
    )
    clean_metrics = compute_slop_metrics(clean_en, "en", lexicon)
    sloppy_metrics = compute_slop_metrics(sloppy_en, "en", lexicon)
    assert clean_metrics["slop_hits"] == 0
    assert clean_metrics["anti_slop_score"] == 1.0
    assert sloppy_metrics["slop_hits"] >= 6
    assert sloppy_metrics["anti_slop_score"] < clean_metrics["anti_slop_score"]


def test_zh_constraints_validation() -> None:
    good_zh = (
        "## 问题背景\n"
        "本地多卡推理网关在高峰期出现队列堆积，单请求长思维链占满显存带宽。\n\n"
        "## 核心设计\n"
        "| 策略 | 突发承接 | 实现复杂度 |\n"
        "| :--- | :--- | :--- |\n"
        "| 令牌桶 | 支持短时突发 | 低 |\n"
        "| 漏桶 | 恒定速率平滑 | 中 |\n"
        "| 滑动窗口 | 边界平滑精准 | 中 |\n\n"
        "## 风险与回滚\n"
        "- 限流阈值误配置时通过配置中心一键切回直通模式。\n"
        "- 当错误率超过百分之五且持续三十秒时触发半开熔断保护。"
    )
    constraints = {
        "min_chars": 100,
        "max_chars": 400,
        "required_headings": ["## 问题背景", "## 核心设计", "## 风险与回滚"],
        "require_markdown_table": True,
        "min_bullets": 2,
        "forbidden_phrases": ["赋能", "抓手"],
    }
    score, violations, _ = evaluate_writing_constraints(good_zh, "zh", constraints)
    assert score == 1.0
    assert violations == []

    bad_zh = "## 问题背景\n这是一个全面赋能业务抓手的简短方案。"
    bad_score, bad_violations, _ = evaluate_writing_constraints(bad_zh, "zh", constraints)
    assert bad_score < 0.5
    assert len(bad_violations) >= 4


def test_diversity_catches_repetitive_loops() -> None:
    repetitive = " ".join(["the server crashed again now"] * 30)
    natural = (
        "The night shift technician tightened the bronze valve, checked the pressure gauge "
        "near the north boiler, logged two readings in pencil, and walked outside into the cold rain "
        "where sparrows had gathered along the steel roof gutter before dawn broke over the harbor."
    )
    assert compute_diversity_score(repetitive, "en") < compute_diversity_score(natural, "en")


def test_parse_judge_json_valid_and_malformed() -> None:
    parsed = parse_judge_json(
        '```json\n{"scores": [8, 9, 8, 9, 8], "overall": 8.4, "rationale": "Strong prose."}\n```'
    )
    assert parsed is not None
    score, rationale = parsed
    assert score == 0.84
    assert rationale == "Strong prose."

    assert parse_judge_json("not valid json at all") is None
