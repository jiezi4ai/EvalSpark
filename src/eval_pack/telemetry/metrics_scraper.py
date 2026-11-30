"""Prometheus /metrics scraper and delta calculator for llama-server."""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

_METRIC_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[+-]?Inf|NaN)$"
)

_TARGET_METRICS = (
    "llamacpp:prompt_tokens_total",
    "llamacpp:prompt_seconds_total",
    "llamacpp:tokens_predicted_total",
    "llamacpp:tokens_predicted_seconds_total",
    "llamacpp:spec_decode_num_draft_tokens_total",
    "llamacpp:spec_decode_num_accepted_tokens_total",
    "llamacpp:spec_decode_num_drafts_total",
    "llamacpp:n_decode_total",
)


def derive_metrics_url(target_base_url: str, explicit_metrics_url: str | None = None) -> str:
    """Derive the llama-server Prometheus `/metrics` URL from an OpenAI base URL."""
    if explicit_metrics_url and explicit_metrics_url.strip():
        return explicit_metrics_url.strip().rstrip("/")
    parsed = urlsplit(target_base_url.strip())
    if not parsed.scheme or not parsed.netloc:
        raise ValueError(f"Cannot derive metrics URL from invalid base URL: {target_base_url}")
    return f"{parsed.scheme}://{parsed.netloc}/metrics"


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse relevant `llamacpp:*` counters from Prometheus text exposition format."""
    totals: dict[str, float] = {}
    target_set = set(_TARGET_METRICS)
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _METRIC_LINE_RE.match(line)
        if not match:
            continue
        name, val_str = match.group(1), match.group(2)
        if name not in target_set:
            continue
        try:
            val = float(val_str)
        except ValueError:
            continue
        totals[name] = totals.get(name, 0.0) + val
    return totals


def scrape_prometheus_metrics(
    metrics_url: str,
    api_key: str = "",
    timeout_seconds: float = 5.0,
) -> dict[str, float] | None:
    """Fetch and parse `/metrics` from llama-server; return None if unavailable."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            resp = client.get(metrics_url, headers=headers)
            if resp.status_code >= 400:
                logger.debug("Metrics endpoint %s returned HTTP %s", metrics_url, resp.status_code)
                return None
            parsed = parse_prometheus_metrics(resp.text)
            return parsed or None
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unable to scrape Prometheus metrics from %s: %s", metrics_url, exc)
        return None


def compute_prometheus_delta(
    before: dict[str, float] | None,
    after: dict[str, float] | None,
) -> dict[str, Any] | None:
    """Compute suite/run throughput and speculative decoding deltas between two scrapes."""
    if not before or not after:
        return None

    def _delta(key: str) -> float:
        return max(0.0, after.get(key, 0.0) - before.get(key, 0.0))

    prompt_tokens = int(round(_delta("llamacpp:prompt_tokens_total")))
    prompt_seconds = _delta("llamacpp:prompt_seconds_total")
    predicted_tokens = int(round(_delta("llamacpp:tokens_predicted_total")))
    predicted_seconds = _delta("llamacpp:tokens_predicted_seconds_total")
    draft_tokens = int(round(_delta("llamacpp:spec_decode_num_draft_tokens_total")))
    accepted_tokens = int(round(_delta("llamacpp:spec_decode_num_accepted_tokens_total")))
    draft_steps = int(round(_delta("llamacpp:spec_decode_num_drafts_total")))
    decode_calls = int(round(_delta("llamacpp:n_decode_total")))

    pp_tok_s = round(prompt_tokens / prompt_seconds, 2) if prompt_seconds > 0 else 0.0
    tg_tok_s = round(predicted_tokens / predicted_seconds, 2) if predicted_seconds > 0 else 0.0
    accept_rate = round((accepted_tokens / draft_tokens) * 100.0, 2) if draft_tokens > 0 else None
    avg_acc_per_step = round(accepted_tokens / draft_steps, 3) if draft_steps > 0 else None

    return {
        "prompt_tokens": prompt_tokens,
        "prompt_seconds": round(prompt_seconds, 3),
        "pp_tok_s": pp_tok_s,
        "predicted_tokens": predicted_tokens,
        "predicted_seconds": round(predicted_seconds, 3),
        "tg_tok_s": tg_tok_s,
        "draft_tokens": draft_tokens,
        "accepted_tokens": accepted_tokens,
        "draft_steps": draft_steps,
        "spec_accept_rate_pct": accept_rate,
        "avg_accepted_per_draft": avg_acc_per_step,
        "decode_calls": decode_calls,
    }
