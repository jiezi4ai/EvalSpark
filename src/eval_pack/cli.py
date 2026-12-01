"""Command-line interface for local-llm-regression-pack."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Optional

import httpx
import typer
from rich.console import Console
from rich.table import Table

from eval_pack.config import (
    get_project_root,
    load_env_settings,
    load_profile,
)
from eval_pack.data_refresh import (
    fetch_hf_rows,
    mutate_coding_dataset,
    update_env_private_seed,
)
from eval_pack.report import (
    compare_runs,
    load_run_summary,
    render_diff_markdown,
    render_single_run_markdown,
)
from eval_pack.runner import SUITE_ORDER, run_regression_suite
from eval_pack.sandbox.docker_exec import DockerCodeExecutor

app = typer.Typer(
    name="eval-pack",
    help="30-minute anti-contamination regression benchmark CLI for local LLMs.",
    no_args_is_help=True,
)
console = Console()


def _probe_openai_endpoint(base_url: str, api_key: str) -> tuple[bool, str]:
    """Perform a lightweight read-only GET /models probe against an OpenAI-compatible endpoint."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        with httpx.Client(timeout=8.0) as client:
            resp = client.get(f"{base_url.rstrip('/')}/models", headers=headers)
            if resp.status_code < 400:
                return True, f"HTTP {resp.status_code}"
            return False, f"HTTP {resp.status_code}"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


@app.command()
def doctor(
    build_sandbox: bool = typer.Option(
        False,
        "--build-sandbox",
        help="Build the Docker coding sandbox image if missing.",
    ),
) -> None:
    """Verify local environment, Docker sandbox availability, and configured API endpoints."""
    env = load_env_settings()
    executor = DockerCodeExecutor(image_name=env.coding_sandbox_image)

    table = Table(title="eval-pack Environment Diagnostics")
    table.add_column("Check", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Details")

    docker_ok = executor.is_docker_available()
    table.add_row(
        "Docker Daemon",
        "[green]OK[/green]" if docker_ok else "[red]UNAVAILABLE[/red]",
        "Ready for isolated coding execution" if docker_ok else "Start Docker daemon",
    )

    if docker_ok and build_sandbox and not executor.image_exists():
        executor.ensure_image()

    image_ok = docker_ok and executor.image_exists()
    table.add_row(
        "Coding Sandbox Image",
        "[green]OK[/green]" if image_ok else "[yellow]NOT BUILT[/yellow]",
        env.coding_sandbox_image if image_ok else "Run `eval-pack doctor --build-sandbox`",
    )

    if env.has_target:
        ok, detail = _probe_openai_endpoint(env.target_base_url, env.target_api_key)
        table.add_row(
            "Target Local LLM",
            "[green]OK[/green]" if ok else "[red]UNREACHABLE[/red]",
            f"model={env.target_model} ({detail})",
        )
    else:
        table.add_row(
            "Target Local LLM",
            "[yellow]UNCONFIGURED[/yellow]",
            "Copy `.env.example` to `.env` and set TARGET_BASE_URL & TARGET_MODEL",
        )

    if env.has_benchmark:
        ok, detail = _probe_openai_endpoint(env.benchmark_base_url, env.benchmark_api_key)
        table.add_row(
            "Benchmark LLM",
            "[green]OK[/green]" if ok else "[red]UNREACHABLE[/red]",
            f"model={env.benchmark_model} ({detail})",
        )
    else:
        table.add_row(
            "Benchmark LLM",
            "[cyan]OPTIONAL (OFF)[/cyan]",
            "Set BENCHMARK_BASE_URL & BENCHMARK_MODEL in `.env` for reference comparison",
        )

    if env.has_judge:
        ok, detail = _probe_openai_endpoint(env.judge_base_url, env.judge_api_key)
        table.add_row(
            "Writing Judge LLM",
            "[green]OK[/green]" if ok else "[red]UNREACHABLE[/red]",
            f"model={env.judge_model} ({detail})",
        )
    else:
        table.add_row(
            "Writing Judge LLM",
            "[cyan]OPTIONAL (OFF)[/cyan]",
            "Deterministic-only writing metrics active (Slop Score + Constraints + Diversity)",
        )

    table.add_row("Custom Seed", "[green]SET[/green]", str(env.eval_private_seed))
    console.print(table)


@app.command()
def run(
    profile: str = typer.Option("fast30", "--profile", "-p", help="Profile name (smoke/fast30/deep) or YAML path."),
    tag: str = typer.Option("local", "--tag", "-t", help="Human-readable label for this run (e.g., qwen3-32b-q4)."),
    only: Optional[str] = typer.Option(
        None,
        "--only",
        help="Comma-separated subset of suites to run (coding,reasoning,agent,writing).",
    ),
    allow_unsafe_local_exec: bool = typer.Option(
        False,
        "--allow-unsafe-local-exec",
        help="Explicitly allow host subprocess fallback if Docker is unavailable (NOT recommended).",
    ),
    max_connections: Optional[int] = typer.Option(
        None,
        "--max-connections",
        min=1,
        max=64,
        help="Override profile max_connections (use 1 for single-slot -np 1 servers).",
    ),
    benchmark_max_connections: Optional[int] = typer.Option(
        None,
        "--benchmark-max-connections",
        min=1,
        max=64,
        help="Optional max_connections override specifically for the benchmark model.",
    ),
    role: str = typer.Option(
        "target",
        "--role",
        help="Model role to evaluate: target, benchmark, or both.",
    ),
    with_benchmark: bool = typer.Option(
        False,
        "--with-benchmark",
        help="Run both target and configured benchmark model, then generate a results + speed comparison.",
    ),
    track_speed: Optional[bool] = typer.Option(
        None,
        "--track-speed/--no-track-speed",
        help="Enable speed proxy (defaults to on when benchmark is involved; off for target-only).",
    ),
    monitor_gpu: bool = typer.Option(
        False,
        "--monitor-gpu/--no-monitor-gpu",
        help="Enable AMD sysfs GPU hardware telemetry polling for target model only (temp/power/util/VRAM).",
    ),
    gpu_poll_interval: float = typer.Option(
        1.0,
        "--gpu-poll-interval",
        min=0.2,
        max=30.0,
        help="GPU hardware polling interval in seconds.",
    ),
    metrics_url: Optional[str] = typer.Option(
        None,
        "--metrics-url",
        help="Optional explicit Prometheus /metrics URL for target model (auto-derived from TARGET_BASE_URL if omitted).",
    ),
    context_length: int = typer.Option(
        65536,
        "--context-length",
        min=1024,
        help="Serving context window in tokens, registered with Inspect for context checks (match the llama-server -c value).",
    ),
) -> None:
    """Execute the regression pack against target and/or benchmark models and archive artifacts."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    env = load_env_settings()
    cfg = load_profile(profile)

    normalized_role = role.strip().lower()
    if normalized_role not in {"target", "benchmark", "both"}:
        raise typer.BadParameter("Invalid --role value. Expected one of: target, benchmark, both.")
    if with_benchmark:
        if normalized_role == "benchmark":
            raise typer.BadParameter("Cannot combine --role benchmark with --with-benchmark.")
        normalized_role = "both"

    if normalized_role in {"target", "both"} and not env.has_target:
        raise typer.BadParameter(
            "Target model endpoint is not configured. Set TARGET_BASE_URL and TARGET_MODEL in `.env`."
        )
    if normalized_role in {"benchmark", "both"} and not env.has_benchmark:
        raise typer.BadParameter(
            "Benchmark model endpoint is not configured. Set BENCHMARK_BASE_URL and BENCHMARK_MODEL in `.env`."
        )

    effective_track_speed = (
        track_speed if track_speed is not None else (normalized_role in {"benchmark", "both"})
    )

    only_set: set[str] | None = None
    if only:
        only_set = {part.strip().lower() for part in only.split(",") if part.strip()}
        invalid = only_set - set(SUITE_ORDER)
        if invalid:
            raise typer.BadParameter(f"Unknown suite(s): {sorted(invalid)}. Valid: {list(SUITE_ORDER)}")

    if normalized_role == "target":
        run_dir = run_regression_suite(
            profile=cfg,
            env=env,
            tag=tag,
            only_suites=only_set,
            allow_unsafe_local_exec=allow_unsafe_local_exec,
            max_connections_override=max_connections,
            context_length=context_length,
            track_speed=effective_track_speed,
            monitor_gpu=monitor_gpu,
            gpu_poll_interval=gpu_poll_interval,
            metrics_url=metrics_url,
            model_role="target",
        )
        summary = load_run_summary(run_dir)
        md = render_single_run_markdown(summary)
        (run_dir / "report.md").write_text(md, encoding="utf-8")
        console.print(md)
        console.print(f"[green]Run archived at:[/green] {run_dir}")
        return

    if normalized_role == "benchmark":
        bench_conns = benchmark_max_connections if benchmark_max_connections is not None else max_connections
        run_dir = run_regression_suite(
            profile=cfg,
            env=env,
            tag=tag,
            only_suites=only_set,
            allow_unsafe_local_exec=allow_unsafe_local_exec,
            max_connections_override=bench_conns,
            context_length=context_length,
            track_speed=effective_track_speed,
            monitor_gpu=False,
            model_role="benchmark",
        )
        summary = load_run_summary(run_dir)
        md = render_single_run_markdown(summary)
        (run_dir / "report.md").write_text(md, encoding="utf-8")
        console.print(md)
        console.print(f"[green]Benchmark run archived at:[/green] {run_dir}")
        return

    # normalized_role == "both": run target (with requested local telemetry) and benchmark (results + speed only)
    target_dir = run_regression_suite(
        profile=cfg,
        env=env,
        tag=tag,
        only_suites=only_set,
        allow_unsafe_local_exec=allow_unsafe_local_exec,
        max_connections_override=max_connections,
        context_length=context_length,
        track_speed=effective_track_speed,
        monitor_gpu=monitor_gpu,
        gpu_poll_interval=gpu_poll_interval,
        metrics_url=metrics_url,
        model_role="target",
    )
    target_summary = load_run_summary(target_dir)
    target_md = render_single_run_markdown(target_summary)
    (target_dir / "report.md").write_text(target_md, encoding="utf-8")
    console.print(target_md)
    console.print(f"[green]Target run archived at:[/green] {target_dir}")

    bench_dir = run_regression_suite(
        profile=cfg,
        env=env,
        tag=f"{tag}-benchmark",
        only_suites=only_set,
        allow_unsafe_local_exec=allow_unsafe_local_exec,
        max_connections_override=benchmark_max_connections,
        context_length=context_length,
        track_speed=effective_track_speed,
        monitor_gpu=False,
        model_role="benchmark",
    )
    bench_summary = load_run_summary(bench_dir)
    bench_md = render_single_run_markdown(bench_summary)
    (bench_dir / "report.md").write_text(bench_md, encoding="utf-8")
    console.print(bench_md)
    console.print(f"[green]Benchmark run archived at:[/green] {bench_dir}")

    diff = compare_runs(bench_summary, target_summary, benchmark_mode=True)
    comp_md = render_diff_markdown(diff)
    comp_md_path = target_dir / "benchmark_comparison.md"
    comp_json_path = target_dir / "benchmark_comparison.json"
    comp_md_path.write_text(comp_md, encoding="utf-8")
    comp_json_path.write_text(json.dumps(diff, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(comp_md)
    console.print(f"[green]Benchmark comparison saved to:[/green] {comp_md_path}")


@app.command()
def compare(
    baseline_dir: Path = typer.Argument(..., help="Baseline run directory containing summary.json."),
    candidate_dir: Path = typer.Argument(..., help="Candidate run directory containing summary.json."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Optional path to write Markdown diff report."),
    threshold: Optional[float] = typer.Option(
        None,
        "--threshold",
        help="Override regression threshold (e.g., -0.03 means >3% drop flags regression).",
    ),
    benchmark: Optional[bool] = typer.Option(
        None,
        "--benchmark/--no-benchmark",
        help="Compare only results and generation speed (auto-detected if either run has model_role=benchmark).",
    ),
) -> None:
    """Compare two regression or benchmark runs and highlight deltas and sample-level flips."""
    baseline = load_run_summary(baseline_dir)
    candidate = load_run_summary(candidate_dir)
    diff = compare_runs(
        baseline,
        candidate,
        regression_threshold=threshold,
        benchmark_mode=benchmark,
    )
    md = render_diff_markdown(diff)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md, encoding="utf-8")
        output.with_suffix(".json").write_text(
            json.dumps(diff, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        console.print(f"[green]Saved diff report to:[/green] {output}")
    else:
        console.print(md)

    if diff.get("comparison_mode") != "benchmark" and diff["verdict"] != "PASS":
        raise typer.Exit(code=1)


@app.command("refresh-data")
def refresh_data(
    seed: int = typer.Option(..., "--seed", help="New custom integer seed for anti-contamination rotation (not a credential)."),
    mutate_coding: bool = typer.Option(
        True,
        "--mutate-coding/--no-mutate-coding",
        help="Generate an AST-mutated coding dataset under datasets/refreshed/.",
    ),
    write_env: bool = typer.Option(
        False,
        "--write-env",
        help="Persist EVAL_PRIVATE_SEED into local `.env`.",
    ),
    hf_dataset: Optional[str] = typer.Option(
        None,
        "--hf-dataset",
        help="Optional HuggingFace dataset repo to fetch fresh rows (e.g., livecodebench/code_generation_lite).",
    ),
    hf_config: str = typer.Option("default", "--hf-config", help="HuggingFace dataset config name."),
    hf_after: Optional[str] = typer.Option(
        None,
        "--hf-after",
        help="Filter fetched HuggingFace rows strictly after YYYY-MM-DD.",
    ),
    hf_limit: int = typer.Option(20, "--hf-limit", help="Maximum rows to fetch from HuggingFace."),
) -> None:
    """Rotate custom reasoning seed, create AST-mutated coding variants, or pull post-cutoff HF rows."""
    root = get_project_root()
    refreshed_dir = root / "datasets" / "refreshed"
    refreshed_dir.mkdir(parents=True, exist_ok=True)

    if write_env:
        update_env_private_seed(root / ".env", seed)
        console.print(f"[green]Updated EVAL_PRIVATE_SEED={seed} in .env[/green]")

    if mutate_coding:
        out_file = refreshed_dir / f"coding_mutated_{seed}.jsonl"
        count = mutate_coding_dataset(
            source_path=root / "datasets" / "coding_core.jsonl",
            output_path=out_file,
            seed=seed,
        )
        console.print(f"[green]Generated {count} AST-mutated coding tasks at:[/green] {out_file}")

    if hf_dataset:
        rows = fetch_hf_rows(
            dataset_repo=hf_dataset,
            config_name=hf_config,
            limit=hf_limit,
            after_date=hf_after,
        )
        safe_name = hf_dataset.replace("/", "_")
        out_hf = refreshed_dir / f"{safe_name}_{seed}.jsonl"
        with out_hf.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        console.print(f"[green]Fetched {len(rows)} HuggingFace rows to:[/green] {out_hf}")


@app.command()
def view(
    run_dir: Optional[Path] = typer.Argument(None, help="Optional run directory (defaults to runs/)."),
    port: int = typer.Option(7575, "--port", help="Localhost port for Inspect AI viewer."),
) -> None:
    """Launch Inspect AI's local web UI bound strictly to 127.0.0.1 for trajectory inspection."""
    log_dir = (run_dir / "inspect_logs") if run_dir else (get_project_root() / "runs")
    cmd = [
        "inspect",
        "view",
        "--log-dir",
        str(log_dir),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    console.print(f"Launching Inspect viewer on http://127.0.0.1:{port} (logs: {log_dir})")
    subprocess.run(cmd, check=False)
