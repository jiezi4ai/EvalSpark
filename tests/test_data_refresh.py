"""Tests for AST coding mutation and custom seed rotation."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from eval_pack.config import get_project_root
from eval_pack.data_refresh import (
    mutate_coding_dataset,
    mutate_coding_item,
    update_env_private_seed,
)


def test_ast_mutated_coding_items_still_pass_mutated_tests(tmp_path: Path) -> None:
    src = get_project_root() / "datasets" / "coding_core.jsonl"
    dst = tmp_path / "coding_mutated.jsonl"
    count = mutate_coding_dataset(src, dst, seed=778899)
    assert count == 20

    mutated_items = [
        json.loads(line) for line in dst.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    # Verify a representative subset (functions + classes) passes its mutated pytest suite
    for item in mutated_items[:6]:
        assert "_v" in item["entry_point"] or "V" in item["entry_point"]
        assert item["entry_point"] in item["prompt"]
        with tempfile.TemporaryDirectory(prefix="verify_mut_") as work:
            w = Path(work)
            (w / "solution.py").write_text(item["reference_solution"], encoding="utf-8")
            (w / "test_solution.py").write_text(item["tests"], encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", str(w / "test_solution.py")],
                cwd=str(w),
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            assert proc.returncode == 0, f"Mutated test failed for {item['id']}:\n{proc.stdout}\n{proc.stderr}"


def test_mutate_coding_item_is_deterministic_per_seed() -> None:
    sample = {
        "id": "demo_01",
        "entry_point": "solve_grid",
        "prompt": "Implement `solve_grid(x)`.",
        "reference_solution": "def solve_grid(x):\n    return x + 1\n",
        "tests": "from solution import solve_grid\ndef test_ok():\n    assert solve_grid(1) == 2\n",
    }
    m1 = mutate_coding_item(sample, seed=101)
    m2 = mutate_coding_item(sample, seed=101)
    m3 = mutate_coding_item(sample, seed=202)
    assert m1["entry_point"] == m2["entry_point"]
    assert m1["entry_point"] != m3["entry_point"]
    assert m1["entry_point"] != "solve_grid"


def test_update_env_private_seed_preserves_other_keys(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("TARGET_MODEL=demo\nEVAL_PRIVATE_SEED=111\n", encoding="utf-8")
    update_env_private_seed(env_file, 999)
    text = env_file.read_text(encoding="utf-8")
    assert "TARGET_MODEL=demo" in text
    assert "EVAL_PRIVATE_SEED=999" in text
    assert "EVAL_PRIVATE_SEED=111" not in text
