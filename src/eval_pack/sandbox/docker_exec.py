"""Hardened Docker sandbox for executing untrusted model-generated Python tests."""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from eval_pack.config import get_project_root

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SandboxResult:
    """Result returned after executing generated code against hidden pytest suites."""

    passed: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    execution_mode: str


class DockerCodeExecutor:
    """Execute Python solutions against pytest suites inside an isolated Docker container.

    Security hardening enforced on every run:
    - `--network=none` (no outbound or LAN network access)
    - `--read-only` root filesystem with bounded `noexec,nosuid` `/tmp`
    - `--cap-drop=ALL` and `--security-opt=no-new-privileges`
    - `--memory=512m`, `--cpus=1.0`, `--pids-limit=64`
    - Non-root user (`1000:1000`) and read-only mount of test files
    """

    def __init__(
        self,
        image_name: str = "eval-pack-coding-sandbox:latest",
        timeout_seconds: int = 20,
        allow_unsafe_local_exec: bool = False,
    ) -> None:
        self.image_name = image_name
        self.timeout_seconds = timeout_seconds
        self.allow_unsafe_local_exec = allow_unsafe_local_exec

    @staticmethod
    def is_docker_available() -> bool:
        """Return True if the Docker CLI can talk to the Docker daemon."""
        if shutil.which("docker") is None:
            return False
        try:
            proc = subprocess.run(
                ["docker", "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def image_exists(self) -> bool:
        """Check whether the configured sandbox Docker image is built locally."""
        try:
            proc = subprocess.run(
                ["docker", "image", "inspect", self.image_name],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def ensure_image(self, dockerfile_path: Path | None = None) -> None:
        """Build the coding sandbox Docker image if it does not already exist."""
        if self.image_exists():
            return
        dockerfile = dockerfile_path or (get_project_root() / "docker" / "coding-sandbox.Dockerfile")
        if not dockerfile.is_file():
            raise FileNotFoundError(f"Coding sandbox Dockerfile not found: {dockerfile}")
        logger.info("Building Docker coding sandbox image '%s'...", self.image_name)
        proc = subprocess.run(
            [
                "docker",
                "build",
                "-t",
                self.image_name,
                "-f",
                str(dockerfile),
                str(dockerfile.parent),
            ],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to build coding sandbox image: {proc.stderr.strip()}")

    def run_pytest(self, solution_code: str, test_code: str) -> SandboxResult:
        """Run `test_code` against `solution_code` in an isolated sandbox."""
        if not solution_code.strip():
            return SandboxResult(
                passed=False,
                returncode=1,
                stdout="",
                stderr="Empty solution code submitted.",
                timed_out=False,
                execution_mode="none",
            )

        if self.is_docker_available():
            self.ensure_image()
            return self._run_in_docker(solution_code, test_code)

        if not self.allow_unsafe_local_exec:
            raise RuntimeError(
                "Docker daemon is unavailable and unsafe local execution is disabled. "
                "Start Docker or explicitly opt into --allow-unsafe-local-exec."
            )

        logger.warning("Running coding evaluation in UNSAFE local subprocess mode.")
        return self._run_unsafe_local(solution_code, test_code)

    def _run_in_docker(self, solution_code: str, test_code: str) -> SandboxResult:
        with tempfile.TemporaryDirectory(prefix="eval_pack_code_") as tmp_dir:
            work_path = Path(tmp_dir)
            (work_path / "solution.py").write_text(solution_code, encoding="utf-8")
            (work_path / "test_solution.py").write_text(test_code, encoding="utf-8")
            # Ensure non-root container user (uid 1000) can read temporary files
            work_path.chmod(0o755)
            (work_path / "solution.py").chmod(0o644)
            (work_path / "test_solution.py").chmod(0o644)

            cmd = [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--tmpfs",
                "/tmp:rw,noexec,nosuid,size=64m",
                "--memory",
                "512m",
                "--cpus",
                "1.0",
                "--pids-limit",
                "64",
                "--user",
                "1000:1000",
                "-e",
                "PYTHONDONTWRITEBYTECODE=1",
                "-e",
                "PYTHONPATH=/workspace",
                "-v",
                f"{work_path}:/workspace:ro",
                self.image_name,
                "pytest",
                "-q",
                "--tb=short",
                "-o",
                "cache_dir=/tmp/pytest_cache",
                "/workspace/test_solution.py",
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
                return SandboxResult(
                    passed=proc.returncode == 0,
                    returncode=proc.returncode,
                    stdout=proc.stdout[-4000:],
                    stderr=proc.stderr[-4000:],
                    timed_out=False,
                    execution_mode="docker",
                )
            except subprocess.TimeoutExpired:
                return SandboxResult(
                    passed=False,
                    returncode=124,
                    stdout="",
                    stderr=f"Execution timed out after {self.timeout_seconds}s in Docker sandbox.",
                    timed_out=True,
                    execution_mode="docker",
                )

    def _run_unsafe_local(self, solution_code: str, test_code: str) -> SandboxResult:
        with tempfile.TemporaryDirectory(prefix="eval_pack_local_") as tmp_dir:
            work_path = Path(tmp_dir)
            (work_path / "solution.py").write_text(solution_code, encoding="utf-8")
            (work_path / "test_solution.py").write_text(test_code, encoding="utf-8")
            cmd = [
                shutil.which("pytest") or "pytest",
                "-q",
                "--tb=short",
                str(work_path / "test_solution.py"),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(work_path),
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
                return SandboxResult(
                    passed=proc.returncode == 0,
                    returncode=proc.returncode,
                    stdout=proc.stdout[-4000:],
                    stderr=proc.stderr[-4000:],
                    timed_out=False,
                    execution_mode="unsafe_local",
                )
            except subprocess.TimeoutExpired:
                return SandboxResult(
                    passed=False,
                    returncode=124,
                    stdout="",
                    stderr=f"Execution timed out after {self.timeout_seconds}s in local mode.",
                    timed_out=True,
                    execution_mode="unsafe_local",
                )
