"""Procedural anti-contamination Reasoning task powered by reasoning-gym."""

from __future__ import annotations

from typing import Any

import reasoning_gym
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Target, mean, scorer, stderr
from inspect_ai.solver import generate, system_message

from eval_pack.tasks import extract_state_text_and_reasoning, token_usage_metadata
from eval_pack.thinking import extract_final_answer
from eval_pack.token_metrics import TokenCounter

REASONING_SYSTEM_PROMPT = (
    "Solve the reasoning problem step by step. "
    "At the very end of your response, provide ONLY the exact final answer wrapped inside "
    "<answer>...</answer> tags without extra commentary inside the tags."
)

# In-memory cache of reasoning-gym datasets keyed by (task_name, size, seed)
_DATASET_CACHE: dict[tuple[str, int, int], Any] = {}


def get_or_create_rg_dataset(task_name: str, size: int, seed: int) -> Any:
    """Return a cached reasoning-gym procedural dataset instance."""
    key = (task_name, size, seed)
    if key not in _DATASET_CACHE:
        _DATASET_CACHE[key] = reasoning_gym.create_dataset(task_name, size=size, seed=seed)
    return _DATASET_CACHE[key]


def build_reasoning_samples(
    task_names: list[str],
    per_task_limit: int,
    private_seed: int,
) -> list[Sample]:
    """Procedurally generate verifiable reasoning samples using a custom anti-contamination seed.

    The seed is for reproducibility + rotation, NOT a secret credential; the built-in
    default is public. Set your own random value and keep it uncommitted for anti-contamination.
    """
    samples: list[Sample] = []
    for task_idx, task_name in enumerate(task_names):
        derived_seed = private_seed + task_idx * 1009
        rg_dataset = get_or_create_rg_dataset(
            task_name=task_name,
            size=per_task_limit,
            seed=derived_seed,
        )
        for item_idx in range(len(rg_dataset)):
            entry = rg_dataset[item_idx]
            samples.append(
                Sample(
                    id=f"rg_{task_name}_{item_idx:02d}",
                    input=str(entry["question"]),
                    target=str(entry.get("answer", "")),
                    metadata={
                        "rg_task": task_name,
                        "rg_size": per_task_limit,
                        "rg_seed": derived_seed,
                        "rg_index": item_idx,
                    },
                )
            )
    return samples


def score_reasoning_entry(
    task_name: str,
    size: int,
    seed: int,
    index: int,
    candidate_answer: str,
) -> float:
    """Score a candidate answer deterministically via reasoning-gym's native verifier."""
    rg_dataset = get_or_create_rg_dataset(task_name=task_name, size=size, seed=seed)
    entry = rg_dataset[index]
    raw_score = rg_dataset.score_answer(answer=candidate_answer, entry=entry)
    return float(max(0.0, min(1.0, raw_score)))


@scorer(metrics=[mean(), stderr()])
def reasoning_gym_scorer(token_counter: TokenCounter | None = None):
    """Inspect AI scorer invoking reasoning-gym's algorithmic verifier."""

    async def score(state: Any, target: Target) -> Score:
        raw_text, reasoning_content = extract_state_text_and_reasoning(state)
        extracted, parsed = extract_final_answer(raw_text, reasoning_content=reasoning_content)
        token_meta = await token_usage_metadata(token_counter, parsed, scope="single_turn")
        rg_task = state.metadata["rg_task"]
        rg_size = int(state.metadata["rg_size"])
        rg_seed = int(state.metadata["rg_seed"])
        rg_index = int(state.metadata["rg_index"])

        value = score_reasoning_entry(
            task_name=rg_task,
            size=rg_size,
            seed=rg_seed,
            index=rg_index,
            candidate_answer=extracted,
        )

        return Score(
            value=value,
            answer=extracted,
            explanation=f"rg_task={rg_task} | extracted='{extracted}' | target='{target.text}'",
            metadata={
                "category": rg_task,
                "truncated_thinking": parsed.truncated_thinking,
                "thinking_chars": parsed.thinking_chars,
                "final_chars": parsed.final_chars,
                **token_meta,
            },
        )

    return score


@task
def reasoning_regression_task(
    tasks: list[str] | None = None,
    per_task_limit: int = 4,
    private_seed: int = 20261127,
    token_counter: TokenCounter | None = None,
) -> Task:
    """Create the Inspect AI procedural Reasoning regression task."""
    selected_tasks = tasks or [
        "knights_knaves",
        "propositional_logic",
        "zebra_puzzles",
        "shortest_path",
        "polynomial_equations",
        "countdown",
        "caesar_cipher",
    ]
    samples = build_reasoning_samples(
        task_names=selected_tasks,
        per_task_limit=per_task_limit,
        private_seed=private_seed,
    )
    return Task(
        name="reasoning_regression",
        dataset=MemoryDataset(samples=samples, name="reasoning_gym_procedural"),
        solver=[
            system_message(REASONING_SYSTEM_PROMPT),
            generate(),
        ],
        scorer=reasoning_gym_scorer(token_counter=token_counter),
    )
