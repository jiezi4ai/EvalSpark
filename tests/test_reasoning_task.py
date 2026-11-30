"""Tests for procedural Reasoning Gym dataset generation and deterministic scoring."""

from eval_pack.tasks.reasoning import build_reasoning_samples, score_reasoning_entry


def test_reasoning_seed_determinism_and_rotation() -> None:
    tasks = ["knights_knaves", "propositional_logic", "shortest_path", "caesar_cipher"]
    samples_a = build_reasoning_samples(tasks, per_task_limit=2, private_seed=20261127)
    samples_b = build_reasoning_samples(tasks, per_task_limit=2, private_seed=20261127)
    samples_c = build_reasoning_samples(tasks, per_task_limit=2, private_seed=99999999)

    assert len(samples_a) == 8
    assert [s.input for s in samples_a] == [s.input for s in samples_b]
    assert [s.input for s in samples_a] != [s.input for s in samples_c]


def test_reasoning_verifier_scores_ground_truth_and_wrong_answer() -> None:
    tasks = ["knights_knaves", "caesar_cipher", "zebra_puzzles", "countdown"]
    samples = build_reasoning_samples(tasks, per_task_limit=1, private_seed=424242)
    for sample in samples:
        meta = sample.metadata
        assert meta is not None
        correct_score = score_reasoning_entry(
            task_name=meta["rg_task"],
            size=meta["rg_size"],
            seed=meta["rg_seed"],
            index=meta["rg_index"],
            candidate_answer=str(sample.target),
        )
        wrong_score = score_reasoning_entry(
            task_name=meta["rg_task"],
            size=meta["rg_size"],
            seed=meta["rg_seed"],
            index=meta["rg_index"],
            candidate_answer="__obviously_wrong_answer__",
        )
        assert correct_score == 1.0
        assert wrong_score < 1.0
