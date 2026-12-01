"""Local transparent HTTP proxy to capture per-request llama.cpp timings and token stats."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
        "accept-encoding",
    }
)
_RESPONSE_SKIP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-length",
        "content-encoding",
    }
)


@dataclass(frozen=True)
class RequestTimingRecord:
    """Per-request inference speed and speculative decoding telemetry."""

    timestamp_utc: str
    suite: str
    path: str
    status_code: int
    wall_seconds: float
    streamed: bool
    prompt_n: int
    prompt_ms: float
    prompt_per_second: float
    predicted_n: int
    predicted_ms: float
    predicted_per_second: float
    cache_n: int
    draft_n: int
    draft_n_accepted: int
    usage_prompt_tokens: int
    usage_completion_tokens: int
    ttft_ms: float = 0.0
    speed_source: str = "timings"


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on a non-empty sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * (pct / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_values[lo]
    frac = rank - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _distribution_stats(values: list[float]) -> dict[str, float]:
    """Return count, mean, p50, p95, min, max for a metric series."""
    clean = sorted(v for v in values if v > 0.0)
    if not clean:
        return {
            "count": 0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "count": len(clean),
        "mean": round(sum(clean) / len(clean), 2),
        "p50": round(_percentile(clean, 50.0), 2),
        "p95": round(_percentile(clean, 95.0), 2),
        "min": round(clean[0], 2),
        "max": round(clean[-1], 2),
    }


def _merge_interval_seconds(intervals: list[tuple[float, float]]) -> float:
    """Return total duration covered by the union of `[start, end]` intervals."""
    clean = sorted((s, e) for s, e in intervals if e > s)
    if not clean:
        return 0.0
    total = 0.0
    cur_s, cur_e = clean[0]
    for s, e in clean[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def _record_end_timestamp(rec: RequestTimingRecord) -> float | None:
    try:
        return datetime.fromisoformat(rec.timestamp_utc).timestamp()
    except ValueError:
        return None


def _aggregate_records(records: list[RequestTimingRecord]) -> dict[str, Any]:
    """Aggregate a list of request timing records into throughput and speculative stats."""
    total_prompt_n = sum(r.prompt_n for r in records)
    total_prompt_ms = sum(r.prompt_ms for r in records)
    total_pred_n = sum(r.predicted_n for r in records)
    total_pred_ms = sum(r.predicted_ms for r in records)
    total_usage_prompt = sum(r.usage_prompt_tokens for r in records)
    total_usage_completion = sum(r.usage_completion_tokens for r in records)
    total_cache_n = sum(r.cache_n for r in records)
    total_draft_n = sum(r.draft_n for r in records)
    total_draft_acc = sum(r.draft_n_accepted for r in records)
    total_wall_s = sum(r.wall_seconds for r in records)

    effective_prompt_tokens = total_prompt_n if total_prompt_n > 0 else total_usage_prompt
    effective_generated_tokens = total_pred_n if total_pred_n > 0 else total_usage_completion

    weighted_pp = (
        round(total_prompt_n / (total_prompt_ms / 1000.0), 2) if total_prompt_ms > 0 else 0.0
    )
    if total_pred_ms > 0:
        weighted_tg = round(total_pred_n / (total_pred_ms / 1000.0), 2)
    elif effective_generated_tokens > 0 and total_wall_s > 0:
        total_decode_s = sum(
            max(r.wall_seconds - (r.ttft_ms / 1000.0), 0.001)
            if (r.streamed and 0.0 < (r.ttft_ms / 1000.0) < r.wall_seconds)
            else r.wall_seconds
            for r in records
            if r.usage_completion_tokens > 0 or r.predicted_n > 0
        )
        weighted_tg = (
            round(effective_generated_tokens / total_decode_s, 2) if total_decode_s > 0 else 0.0
        )
    else:
        weighted_tg = 0.0

    weighted_e2e_tg = (
        round(effective_generated_tokens / total_wall_s, 2)
        if total_wall_s > 0 and effective_generated_tokens > 0
        else 0.0
    )

    wall_intervals: list[tuple[float, float]] = []
    decode_intervals: list[tuple[float, float]] = []
    for r in records:
        end_ts = _record_end_timestamp(r)
        if end_ts is None or r.wall_seconds <= 0.0:
            continue
        wall_intervals.append((end_ts - r.wall_seconds, end_ts))
        if r.predicted_n > 0 or r.usage_completion_tokens > 0:
            if r.predicted_ms > 0.0:
                dec_s = min(r.wall_seconds, r.predicted_ms / 1000.0)
            elif r.streamed and 0.0 < (r.ttft_ms / 1000.0) < r.wall_seconds:
                dec_s = max(r.wall_seconds - (r.ttft_ms / 1000.0), 0.001)
            else:
                dec_s = r.wall_seconds
            decode_intervals.append((end_ts - dec_s, end_ts))

    concurrent_wall_s = _merge_interval_seconds(wall_intervals) or total_wall_s
    concurrent_decode_s = _merge_interval_seconds(decode_intervals)
    aggregate_e2e_tg = (
        round(effective_generated_tokens / concurrent_wall_s, 2)
        if concurrent_wall_s > 0 and effective_generated_tokens > 0
        else 0.0
    )
    aggregate_tg = (
        round(effective_generated_tokens / concurrent_decode_s, 2)
        if concurrent_decode_s > 0 and effective_generated_tokens > 0
        else weighted_tg
    )
    spec_accept_rate = (
        round((total_draft_acc / total_draft_n) * 100.0, 2) if total_draft_n > 0 else None
    )

    return {
        "request_count": len(records),
        "wall_seconds": round(total_wall_s, 2),
        "concurrent_wall_seconds": round(concurrent_wall_s, 2),
        "prompt_tokens": effective_prompt_tokens,
        "generated_tokens": effective_generated_tokens,
        "cache_hit_tokens": total_cache_n,
        "weighted_pp_tok_s": weighted_pp,
        "weighted_tg_tok_s": weighted_tg,
        "weighted_e2e_tg_tok_s": weighted_e2e_tg,
        "aggregate_tg_tok_s": aggregate_tg,
        "aggregate_e2e_tg_tok_s": aggregate_e2e_tg,
        "pp_tok_s": _distribution_stats([r.prompt_per_second for r in records]),
        "tg_tok_s": _distribution_stats([r.predicted_per_second for r in records]),
        "ttft_ms": _distribution_stats([r.ttft_ms for r in records]),
        "prompt_ms": _distribution_stats([r.prompt_ms for r in records]),
        "draft_n": total_draft_n,
        "draft_n_accepted": total_draft_acc,
        "spec_accept_rate_pct": spec_accept_rate,
    }


def summarize_timing_records(records: list[RequestTimingRecord]) -> dict[str, Any]:
    """Summarize captured request timings overall and grouped by benchmark suite."""
    by_suite: dict[str, list[RequestTimingRecord]] = {}
    for rec in records:
        by_suite.setdefault(rec.suite, []).append(rec)

    return {
        "overall": _aggregate_records(records),
        "suites": {
            suite: _aggregate_records(suite_records)
            for suite, suite_records in by_suite.items()
        },
    }


def _extract_metrics_from_payload(
    payload: dict[str, Any],
    acc: dict[str, Any],
) -> None:
    """Update accumulated timings and token usage from a JSON completion chunk or response."""
    timings = payload.get("timings")
    if isinstance(timings, dict):
        acc["timings"] = timings
    usage = payload.get("usage")
    if isinstance(usage, dict):
        acc["usage"] = usage


def _chunk_has_output_token(chunk: dict[str, Any]) -> bool:
    """Return True if an SSE completion chunk carries generated content, reasoning, or tool calls."""
    choices = chunk.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
            return True
    return False


def _build_record(
    *,
    suite: str,
    path: str,
    status_code: int,
    wall_seconds: float,
    streamed: bool,
    acc: dict[str, Any],
    ttft_seconds: float | None = None,
) -> RequestTimingRecord | None:
    """Convert extracted timings/usage dictionaries into a RequestTimingRecord."""
    timings = acc.get("timings")
    usage = acc.get("usage")
    if not isinstance(timings, dict) and not isinstance(usage, dict):
        return None

    t = timings if isinstance(timings, dict) else {}
    u = usage if isinstance(usage, dict) else {}

    prompt_n = int(t.get("prompt_n") or 0)
    prompt_ms = float(t.get("prompt_ms") or 0.0)
    pp = float(t.get("prompt_per_second") or 0.0)
    if pp <= 0.0 and prompt_n > 0 and prompt_ms > 0.0:
        pp = prompt_n / (prompt_ms / 1000.0)

    predicted_n = int(t.get("predicted_n") or 0)
    predicted_ms = float(t.get("predicted_ms") or 0.0)
    tg = float(t.get("predicted_per_second") or 0.0)
    if tg <= 0.0 and predicted_n > 0 and predicted_ms > 0.0:
        tg = predicted_n / (predicted_ms / 1000.0)

    usage_prompt_tokens = int(u.get("prompt_tokens") or 0)
    usage_completion_tokens = int(u.get("completion_tokens") or 0)
    ttft_ms = round(ttft_seconds * 1000.0, 3) if ttft_seconds is not None and ttft_seconds > 0.0 else 0.0

    if tg > 0.0:
        speed_source = "timings"
    elif usage_completion_tokens > 0 and wall_seconds > 0.0:
        if streamed and ttft_seconds is not None and 0.0 < ttft_seconds < wall_seconds:
            tg = usage_completion_tokens / (wall_seconds - ttft_seconds)
            speed_source = "usage_stream"
        else:
            tg = usage_completion_tokens / wall_seconds
            speed_source = "usage_wall"
    else:
        speed_source = "none"

    return RequestTimingRecord(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        suite=suite,
        path=path,
        status_code=status_code,
        wall_seconds=round(wall_seconds, 4),
        streamed=streamed,
        prompt_n=prompt_n,
        prompt_ms=round(prompt_ms, 3),
        prompt_per_second=round(pp, 3),
        predicted_n=predicted_n,
        predicted_ms=round(predicted_ms, 3),
        predicted_per_second=round(tg, 3),
        cache_n=int(t.get("cache_n") or 0),
        draft_n=int(t.get("draft_n") or 0),
        draft_n_accepted=int(t.get("draft_n_accepted") or 0),
        usage_prompt_tokens=usage_prompt_tokens,
        usage_completion_tokens=usage_completion_tokens,
        ttft_ms=ttft_ms,
        speed_source=speed_source,
    )


class LocalSpeedProxy:
    """In-process localhost proxy forwarding OpenAI API requests while capturing llama.cpp timings."""

    def __init__(
        self,
        upstream_base_url: str,
        timings_path: Path | None = None,
        timeout_seconds: float = 1800.0,
    ) -> None:
        parsed = urlsplit(upstream_base_url.strip().rstrip("/"))
        if not parsed.scheme or not parsed.netloc:
            raise ValueError(f"Invalid upstream_base_url: {upstream_base_url}")
        self._upstream_origin = f"{parsed.scheme}://{parsed.netloc}"
        self._base_path = parsed.path.rstrip("/")
        self._timings_path = timings_path
        self._timeout_seconds = timeout_seconds

        self._active_suite = "unknown"
        self._lock = threading.Lock()
        self._records: list[RequestTimingRecord] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._client: httpx.Client | None = None

    @property
    def base_url(self) -> str:
        """Return the proxy OpenAI-compatible base URL bound strictly to 127.0.0.1."""
        if self._server is None:
            raise RuntimeError("LocalSpeedProxy is not running.")
        port = self._server.server_address[1]
        return f"http://127.0.0.1:{port}{self._base_path}"

    def set_active_suite(self, suite_name: str) -> None:
        """Tag subsequent requests with the active benchmark suite name."""
        with self._lock:
            self._active_suite = suite_name

    def get_records(self) -> list[RequestTimingRecord]:
        """Return a snapshot list of captured RequestTimingRecord items."""
        with self._lock:
            return list(self._records)

    def _append_record(self, record: RequestTimingRecord) -> None:
        with self._lock:
            self._records.append(record)
            if self._timings_path is not None:
                self._timings_path.parent.mkdir(parents=True, exist_ok=True)
                with self._timings_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    def start(self) -> str:
        """Start the background proxy HTTP server and return its base URL."""
        if self._server is not None:
            return self.base_url

        proxy = self
        self._client = httpx.Client(
            timeout=httpx.Timeout(self._timeout_seconds, connect=30.0),
            follow_redirects=False,
        )

        class _ProxyHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                logger.debug("SpeedProxy: " + format, *args)

            def _handle_method(self, method: str) -> None:
                content_len = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(content_len) if content_len > 0 else None

                # Forward headers intact (including Authorization) without persisting secrets anywhere
                fwd_headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in _HOP_BY_HOP_HEADERS
                }
                target_url = f"{proxy._upstream_origin}{self.path}"
                suite_tag = proxy._active_suite
                t0 = time.monotonic()
                first_token_time: float | None = None
                extracted: dict[str, Any] = {}

                try:
                    assert proxy._client is not None
                    with proxy._client.stream(
                        method,
                        target_url,
                        headers=fwd_headers,
                        content=body,
                    ) as upstream_resp:
                        resp_ct = (upstream_resp.headers.get("content-type") or "").lower()
                        is_sse = "text/event-stream" in resp_ct

                        if is_sse:
                            self.send_response(upstream_resp.status_code)
                            for hk, hv in upstream_resp.headers.items():
                                if hk.lower() in _RESPONSE_SKIP_HEADERS:
                                    continue
                                self.send_header(hk, hv)
                            self.send_header("Connection", "close")
                            self.end_headers()

                            for line in upstream_resp.iter_lines():
                                raw_line = (line + "\n").encode("utf-8")
                                self.wfile.write(raw_line)
                                self.wfile.flush()
                                stripped = line.strip()
                                if stripped.startswith("data:") and stripped != "data: [DONE]":
                                    json_part = stripped[5:].strip()
                                    try:
                                        chunk = json.loads(json_part)
                                        if isinstance(chunk, dict):
                                            if first_token_time is None and _chunk_has_output_token(chunk):
                                                first_token_time = time.monotonic()
                                            _extract_metrics_from_payload(chunk, extracted)
                                    except json.JSONDecodeError:
                                        pass
                        else:
                            resp_bytes = upstream_resp.read()
                            self.send_response(upstream_resp.status_code)
                            for hk, hv in upstream_resp.headers.items():
                                if hk.lower() in _RESPONSE_SKIP_HEADERS:
                                    continue
                                self.send_header(hk, hv)
                            self.send_header("Content-Length", str(len(resp_bytes)))
                            self.send_header("Connection", "close")
                            self.end_headers()
                            self.wfile.write(resp_bytes)
                            self.wfile.flush()

                            if "application/json" in resp_ct and resp_bytes:
                                try:
                                    payload = json.loads(resp_bytes.decode("utf-8"))
                                    if isinstance(payload, dict):
                                        _extract_metrics_from_payload(payload, extracted)
                                except (UnicodeDecodeError, json.JSONDecodeError):
                                    pass

                        elapsed = time.monotonic() - t0
                        ttft_seconds = (
                            (first_token_time - t0) if first_token_time is not None else None
                        )
                        rec = _build_record(
                            suite=suite_tag,
                            path=self.path.split("?", 1)[0],
                            status_code=upstream_resp.status_code,
                            wall_seconds=elapsed,
                            streamed=is_sse,
                            acc=extracted,
                            ttft_seconds=ttft_seconds,
                        )
                        if rec is not None:
                            proxy._append_record(rec)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("SpeedProxy upstream error on %s: %s", self.path, exc)
                    err_body = json.dumps({"error": {"message": str(exc)}}).encode("utf-8")
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(err_body)
                    self.wfile.flush()

            def do_GET(self) -> None:  # noqa: N802
                self._handle_method("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._handle_method("POST")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _ProxyHandler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="eval-pack-speed-proxy",
            daemon=True,
        )
        self._thread.start()
        logger.info("LocalSpeedProxy listening on %s -> %s", self.base_url, self._upstream_origin)
        return self.base_url

    def stop(self) -> dict[str, Any]:
        """Shut down the proxy server and return aggregated timing statistics."""
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._client is not None:
            self._client.close()
            self._client = None
        return summarize_timing_records(self.get_records())

    def __enter__(self) -> LocalSpeedProxy:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
