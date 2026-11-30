"""Tests for Coding dataset integrity and isolated Docker pytest execution."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from eval_pack.config import get_project_root
from eval_pack.sandbox.docker_exec import DockerCodeExecutor
from eval_pack.tasks.coding import load_coding_samples


def test_coding_core_has_20_valid_tasks_and_reference_solutions_pass() -> None:
    dataset_file = get_project_root() / "datasets" / "coding_core.jsonl"
    samples = load_coding_samples(dataset_file)
    assert len(samples) == 20

    raw_items = [
        json.loads(line)
        for line in dataset_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(raw_items) == 20

    # Verify all 20 reference solutions pass their own hidden pytest suites
    for item in raw_items:
        with tempfile.TemporaryDirectory(prefix="verify_ref_") as tmp_dir:
            tmp = Path(tmp_dir)
            (tmp / "solution.py").write_text(item["reference_solution"], encoding="utf-8")
            (tmp / "test_solution.py").write_text(item["tests"], encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", str(tmp / "test_solution.py")],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            assert proc.returncode == 0, f"Reference solution failed for {item['id']}:\n{proc.stdout}\n{proc.stderr}"


def test_docker_executor_rejects_empty_code() -> None:
    executor = DockerCodeExecutor(allow_unsafe_local_exec=False)
    result = executor.run_pytest("", "def test_noop(): assert True")
    assert result.passed is False
    assert "Empty solution" in result.stderr


@pytest.mark.skipif(
    not DockerCodeExecutor.is_docker_available(),
    reason="Docker daemon not available",
)
def test_docker_sandbox_isolation_pass_fail_and_network_blocked() -> None:
    executor = DockerCodeExecutor(timeout_seconds=15, allow_unsafe_local_exec=False)
    if not executor.image_exists():
        pytest.skip("Docker coding sandbox image not yet built; run `eval-pack doctor --build-sandbox`")

    passing = executor.run_pytest(
        "def double(x: int) -> int:\n    return x * 2\n",
        "from solution import double\ndef test_double():\n    assert double(21) == 42\n",
    )
    assert passing.passed is True
    assert passing.execution_mode == "docker"

    failing = executor.run_pytest(
        "def double(x: int) -> int:\n    return x + 1\n",
        "from solution import double\ndef test_double():\n    assert double(21) == 42\n",
    )
    assert failing.passed is False
    assert failing.execution_mode == "docker"

    # Confirm outbound networking is disabled inside the container (--network=none)
    net_test = executor.run_pytest(
        "import socket\n"
        "def can_connect() -> bool:\n"
        "    try:\n"
        "        socket.create_connection(('1.1.1.1', 80), timeout=1)\n"
        "        return True\n"
        "    except OSError:\n"
        "        return False\n",
        "from solution import can_connect\ndef test_no_net():\n    assert can_connect() is False\n",
    )
    assert net_test.passed is True
