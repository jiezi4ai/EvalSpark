"""Bilingual Writing benchmark with deterministic slop/constraint checks and decoupled Judge."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any

import httpx
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Target, mean, scorer, stderr
from inspect_ai.solver import generate, system_message

from eval_pack.config import get_project_root, resolve_safe_path
from eval_pack.tasks import extract_state_text_and_reasoning, token_usage_metadata
from eval_pack.thinking import parse_thinking_output
from eval_pack.token_metrics import TokenCounter

logger = logging.getLogger(__name__)

WRITING_SYSTEM_PROMPT = (
    "You are a skilled writer. Follow every structural, stylistic, length, and forbidden-phrase "
    "constraint strictly. Output only the requested piece without meta commentary."
)

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
_BULLET_RE = re.compile(r"^\s*[-*]\s+\S+", re.MULTILINE)
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$", re.MULTILINE)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def load_slop_lexicon(path: str | Path) -> dict[str, list[str]]:
    """Load the bilingual AI-slop phrase lexicon from JSON."""
    resolved = path if isinstance(path, Path) else resolve_safe_path(get_project_root(), path)
    with resolved.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return {
        "en": [str(p).lower() for p in data.get("en", [])],
        "zh": [str(p) for p in data.get("zh", [])],
    }


def count_length(text: str, language: str) -> int:
    """Count Chinese characters for 'zh' or English word tokens for 'en'."""
    if language == "zh":
        return len(_CJK_CHAR_RE.findall(text))
    return len(_WORD_RE.findall(text))


def compute_slop_metrics(
    text: str,
    language: str,
    lexicon: dict[str, list[str]],
) -> dict[str, Any]:
    """Compute AI-slop phrase density and normalized anti-slop score in [0.0, 1.0]."""
    phrases = lexicon.get(language, [])
    haystack = text.lower() if language == "en" else text
    hits: dict[str, int] = {}
    total_hits = 0
    for phrase in phrases:
        if not phrase:
            continue
        count = haystack.count(phrase)
        if count > 0:
            hits[phrase] = count
            total_hits += count

    length = max(count_length(text, language), 1)
    # Density per 500 chars (zh) or 500 words (en)
    density = (total_hits / length) * 500.0
    # 0 hits -> 1.0; >= 5 hits per 500 units -> 0.0
    anti_slop_score = max(0.0, 1.0 - (density / 5.0))
    return {
        "slop_hits": total_hits,
        "slop_matches": hits,
        "slop_density_per_500": round(density, 3),
        "anti_slop_score": round(anti_slop_score, 4),
    }


def compute_diversity_score(text: str, language: str) -> float:
    """Measure lexical diversity and penalize repetitive 4-gram loops."""
    if language == "zh":
        tokens = _CJK_CHAR_RE.findall(text)
    else:
        tokens = [w.lower() for w in _WORD_RE.findall(text)]

    if len(tokens) < 20:
        return 0.0 if not tokens else 0.5

    # Unique 4-gram ratio strongly catches degenerative looping in quantized local models
    ngrams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
    unique_4gram_ratio = len(set(ngrams)) / max(len(ngrams), 1)

    # Windowed TTR (window=100) avoids penalizing longer pieces unfairly
    window = min(100, len(tokens))
    ttrs = [
        len(set(tokens[i : i + window])) / window
        for i in range(0, len(tokens) - window + 1, max(window // 2, 1))
    ]
    avg_ttr = sum(ttrs) / max(len(ttrs), 1)
    # Normalize TTR softly (healthy prose typically sits around 0.55 - 0.85)
    ttr_component = min(1.0, avg_ttr / 0.65)
    return round(0.6 * unique_4gram_ratio + 0.4 * ttr_component, 4)


def evaluate_writing_constraints(
    text: str,
    language: str,
    constraints: dict[str, Any],
) -> tuple[float, list[str], dict[str, Any]]:
    """Deterministically verify length, headings, tables, bullets, and forbidden phrases."""
    checks_total = 0
    checks_passed = 0
    violations: list[str] = []

    length = count_length(text, language)
    min_len = constraints.get("min_chars" if language == "zh" else "min_words")
    max_len = constraints.get("max_chars" if language == "zh" else "max_words")
    if min_len is not None or max_len is not None:
        checks_total += 1
        lo = int(min_len or 0)
        hi = int(max_len or 10**9)
        if lo <= length <= hi:
            checks_passed += 1
        else:
            violations.append(f"Length {length} outside [{lo}, {hi}]")

    for heading in constraints.get("required_headings", []):
        checks_total += 1
        if heading in text:
            checks_passed += 1
        else:
            violations.append(f"Missing heading '{heading}'")

    if constraints.get("require_markdown_table"):
        checks_total += 1
        if _TABLE_SEP_RE.search(text):
            checks_passed += 1
        else:
            violations.append("Missing Markdown table")

    min_bullets = int(constraints.get("min_bullets", 0))
    if min_bullets > 0:
        checks_total += 1
        bullet_count = len(_BULLET_RE.findall(text))
        if bullet_count >= min_bullets:
            checks_passed += 1
        else:
            violations.append(f"Bullet count {bullet_count} < {min_bullets}")

    forbidden = constraints.get("forbidden_phrases", [])
    if forbidden:
        checks_total += 1
        haystack = text.lower() if language == "en" else text
        found_forbidden = [
            phrase
            for phrase in forbidden
            if (phrase.lower() if language == "en" else phrase) in haystack
        ]
        if not found_forbidden:
            checks_passed += 1
        else:
            violations.append(f"Used forbidden phrases: {found_forbidden}")

    score = (checks_passed / checks_total) if checks_total > 0 else 1.0
    details = {
        "length": length,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "constraint_score": round(score, 4),
    }
    return score, violations, details


def parse_judge_json(raw_content: str) -> tuple[float, str] | None:
    """Parse structured JSON `{scores: [...], overall: 0-10, rationale: ...}` from a Judge model."""
    match = _JSON_OBJECT_RE.search(raw_content or "")
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None

    scores = payload.get("scores")
    overall = payload.get("overall")
    rationale = str(payload.get("rationale", "")).strip()

    numeric_score: float | None = None
    if isinstance(overall, (int, float)):
        numeric_score = float(overall)
    elif isinstance(scores, list) and scores and all(isinstance(v, (int, float)) for v in scores):
        numeric_score = sum(float(v) for v in scores) / len(scores)

    if numeric_score is None:
        return None
    normalized = max(0.0, min(1.0, numeric_score / 10.0))
    return round(normalized, 4), rationale


async def call_writing_judge(
    prompt: str,
    response_text: str,
    rubric: list[str],
    judge_base_url: str,
    judge_model: str,
    judge_api_key: str,
    timeout_seconds: int = 120,
    max_tokens: int = 3072,
    max_attempts: int = 3,
) -> tuple[float, str] | None:
    """Invoke a decoupled OpenAI-compatible Judge endpoint for rubric-based writing scoring.

    Cloud judges occasionally return an empty completion or a truncated/non-JSON
    response (especially thinking models). A few retries materially improve judge
    coverage without changing the scoring rubric.
    """
    rubric_lines = "\n".join(f"{idx}. {criterion}" for idx, criterion in enumerate(rubric, start=1))
    judge_prompt = (
        "You are an impartial writing evaluator. Score the candidate response strictly against "
        "each rubric criterion on a 0 to 10 integer scale.\n\n"
        f"Original Prompt:\n{prompt}\n\n"
        f"Rubric Criteria:\n{rubric_lines}\n\n"
        f"Candidate Response:\n{response_text}\n\n"
        "Respond ONLY with valid JSON in this exact format:\n"
        '{"scores": [int, ...], "overall": float_0_to_10, "rationale": "concise 1-2 sentence summary"}'
    )
    headers = {"Content-Type": "application/json"}
    if judge_api_key:
        headers["Authorization"] = f"Bearer {judge_api_key}"

    url = f"{judge_base_url.rstrip('/')}/chat/completions"
    attempts = max(1, int(max_attempts))
    last_reason = "unknown error"

    for attempt in range(1, attempts + 1):
        body = {
            "model": judge_model,
            "temperature": 0.0,
            # Thinking judges (e.g. Gemini reasoning models) may spend most of the
            # completion budget on hidden reasoning before emitting the JSON verdict.
            "max_tokens": max_tokens + (attempt - 1) * 1024,
            "messages": [
                {"role": "system", "content": "Output strict JSON only."},
                {"role": "user", "content": judge_prompt},
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                resp = await client.post(url, headers=headers, json=body)
                resp.raise_for_status()
                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                message = choice.get("message") or {}
                content = message.get("content") or ""
                if not content:
                    # Some OpenAI-compatible thinking endpoints put the usable text
                    # in a reasoning field or omit `content` when the budget is spent.
                    content = message.get("reasoning_content") or message.get("reasoning") or ""
                if not content:
                    last_reason = (
                        f"empty completion (finish_reason={choice.get('finish_reason')!r})"
                    )
                else:
                    parsed = parse_judge_json(content)
                    if parsed is not None:
                        return parsed
                    last_reason = "judge response did not contain valid scoring JSON"
        except Exception as exc:  # noqa: BLE001 - optional cloud judge dependency
            last_reason = str(exc)

        if attempt < attempts:
            logger.info(
                "Writing judge attempt %d/%d failed (%s); retrying.",
                attempt,
                attempts,
                last_reason,
            )
            await asyncio.sleep(min(2.0 * attempt, 5.0))

    logger.warning(
        "Writing judge failed after %d attempt(s) (%s); falling back to deterministic metrics.",
        attempts,
        last_reason,
    )
    return None


def load_writing_samples(
    zh_dataset_path: str | Path,
    en_dataset_path: str | Path,
    zh_limit: int,
    en_limit: int,
) -> list[Sample]:
    """Load bilingual Writing samples (WritingBench-style ZH + EQ-Bench-style EN)."""
    samples: list[Sample] = []
    root = get_project_root()

    for path_spec, limit in ((zh_dataset_path, zh_limit), (en_dataset_path, en_limit)):
        if limit <= 0:
            continue
        resolved = path_spec if isinstance(path_spec, Path) else resolve_safe_path(root, path_spec)
        if not resolved.is_file():
            raise FileNotFoundError(f"Writing dataset file not found: {resolved}")
        count = 0
        with resolved.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                item = json.loads(stripped)
                samples.append(
                    Sample(
                        id=str(item["id"]),
                        input=item["prompt"],
                        target=str(item.get("domain", "")),
                        metadata={
                            "language": item["language"],
                            "category": f"{item['language']}_{item.get('domain', 'writing')}",
                            "constraints": item.get("constraints", {}),
                            "rubric": item.get("rubric", []),
                        },
                    )
                )
                count += 1
                if count >= limit:
                    break
    return samples


@scorer(metrics=[mean(), stderr()])
def writing_hybrid_scorer(
    slop_lexicon_path: str = "datasets/slop_lexicon.json",
    judge_base_url: str = "",
    judge_model: str = "",
    judge_api_key: str = "",
    token_counter: TokenCounter | None = None,
):
    """Score writing with deterministic Slop/Constraints/Diversity + optional decoupled Judge."""
    lexicon = load_slop_lexicon(slop_lexicon_path)
    use_judge = bool(judge_base_url and judge_model)

    async def score(state: Any, target: Target) -> Score:
        raw_text, reasoning_content = extract_state_text_and_reasoning(state)
        parsed = parse_thinking_output(raw_text, reasoning_content=reasoning_content)
        token_meta = await token_usage_metadata(token_counter, parsed, scope="single_turn")
        final_text = parsed.final_text
        language = state.metadata["language"]
        constraints = state.metadata.get("constraints", {})
        rubric = state.metadata.get("rubric", [])

        constraint_score, violations, constraint_details = evaluate_writing_constraints(
            text=final_text,
            language=language,
            constraints=constraints,
        )
        slop_metrics = compute_slop_metrics(final_text, language=language, lexicon=lexicon)
        diversity_score = compute_diversity_score(final_text, language=language)

        judge_result: tuple[float, str] | None = None
        if use_judge and final_text:
            judge_result = await call_writing_judge(
                prompt=str(state.input_text),
                response_text=final_text,
                rubric=rubric,
                judge_base_url=judge_base_url,
                judge_model=judge_model,
                judge_api_key=judge_api_key,
            )

        if judge_result is not None:
            judge_score, rationale = judge_result
            final_score = (
                0.55 * judge_score
                + 0.25 * constraint_score
                + 0.12 * slop_metrics["anti_slop_score"]
                + 0.08 * diversity_score
            )
            judge_mode = "llm_judge_plus_deterministic"
        else:
            judge_score = None
            rationale = "Deterministic-only mode"
            final_score = (
                0.45 * constraint_score
                + 0.35 * slop_metrics["anti_slop_score"]
                + 0.20 * diversity_score
            )
            judge_mode = "deterministic_only"

        explanation = (
            f"mode={judge_mode} | constraint={constraint_score:.2f} | "
            f"anti_slop={slop_metrics['anti_slop_score']:.2f} (hits={slop_metrics['slop_hits']}) | "
            f"diversity={diversity_score:.2f}"
        )
        if judge_score is not None:
            explanation += f" | judge={judge_score:.2f} ({rationale})"
        if violations:
            explanation += f" | violations={violations}"

        return Score(
            value=round(final_score, 4),
            answer=final_text[:500],
            explanation=explanation,
            metadata={
                "category": state.metadata.get("category", language),
                "language": language,
                "judge_mode": judge_mode,
                "judge_score": judge_score,
                "diversity_score": diversity_score,
                "violations": violations,
                "truncated_thinking": parsed.truncated_thinking,
                "thinking_chars": parsed.thinking_chars,
                "final_chars": parsed.final_chars,
                **token_meta,
                **constraint_details,
                **slop_metrics,
            },
        )

    return score


@task
def writing_regression_task(
    zh_dataset_path: str = "datasets/writing_zh_core.jsonl",
    en_dataset_path: str = "datasets/writing_en_core.jsonl",
    slop_lexicon_path: str = "datasets/slop_lexicon.json",
    zh_limit: int = 6,
    en_limit: int = 6,
    judge_base_url: str = "",
    judge_model: str = "",
    judge_api_key: str = "",
    token_counter: TokenCounter | None = None,
) -> Task:
    """Create the Inspect AI bilingual Writing regression task."""
    samples = load_writing_samples(
        zh_dataset_path=zh_dataset_path,
        en_dataset_path=en_dataset_path,
        zh_limit=zh_limit,
        en_limit=en_limit,
    )
    return Task(
        name="writing_regression",
        dataset=MemoryDataset(samples=samples, name="writing_bilingual"),
        solver=[
            system_message(WRITING_SYSTEM_PROMPT),
            generate(),
        ],
        scorer=writing_hybrid_scorer(
            slop_lexicon_path=slop_lexicon_path,
            judge_base_url=judge_base_url,
            judge_model=judge_model,
            judge_api_key=judge_api_key,
            token_counter=token_counter,
        ),
    )
