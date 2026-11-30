"""Linux DRM/hwmon sysfs GPU telemetry monitor for AMD ROCm GPUs."""

from __future__ import annotations

import csv
import logging
import math
import re
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_CARD_DIR_RE = re.compile(r"^card(\d+)$")
_PCI_BDF_RE = re.compile(r"^[0-9a-fA-F]{4}:([0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])$")
_GIB = float(1024**3)


@dataclass(frozen=True)
class AmdGpuDevice:
    """Discovered AMD DRM GPU device and its sysfs telemetry paths."""

    gpu_index: int
    card_name: str
    pci_bdf: str
    label: str
    device_dir: Path
    hwmon_dir: Path | None
    vram_total_bytes: int


@dataclass(frozen=True)
class GpuSample:
    """Single point-in-time hardware telemetry reading for one GPU."""

    timestamp_utc: str
    elapsed_seconds: float
    suite: str
    gpu_index: int
    pci_bdf: str
    gpu_label: str
    temp_edge_c: float | None
    temp_junc_c: float | None
    temp_mem_c: float | None
    power_w: float | None
    gpu_util_pct: float | None
    vram_used_bytes: int
    vram_total_bytes: int
    vram_used_gib: float
    vram_util_pct: float
    fan_rpm: float | None
    sclk_mhz: float | None


def _read_text(path: Path) -> str | None:
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None
    return None


def _read_scaled_float(path: Path, divisor: float) -> float | None:
    raw = _read_text(path)
    if raw is None:
        return None
    try:
        return round(float(raw) / divisor, 2)
    except ValueError:
        return None


def _read_int(path: Path, default: int = 0) -> int:
    raw = _read_text(path)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _extract_pci_bdf(device_dir: Path) -> str:
    resolved_name = device_dir.resolve().name
    match = _PCI_BDF_RE.match(resolved_name)
    if match:
        return match.group(1).lower()
    uevent = _read_text(device_dir / "uevent") or ""
    for line in uevent.splitlines():
        if line.startswith("PCI_SLOT_NAME="):
            slot = line.split("=", 1)[1].strip()
            slot_match = _PCI_BDF_RE.match(slot)
            return (slot_match.group(1) if slot_match else slot).lower()
    return resolved_name.lower()


def _infer_gpu_label(device_dir: Path, pci_bdf: str, vram_total_bytes: int, idx: int) -> str:
    product_name = _read_text(device_dir / "product_name")
    if product_name:
        clean = " ".join(product_name.split())
        if len(clean) <= 32:
            return f"{clean} ({pci_bdf})"
    vram_gib = vram_total_bytes / _GIB
    if vram_gib >= 28.0:
        return f"AMD-32G ({pci_bdf})"
    if 18.0 <= vram_gib <= 22.0:
        return f"AMD-20G ({pci_bdf})"
    return f"AMD-GPU{idx} ({pci_bdf})"


def discover_amd_gpus(drm_root: Path = Path("/sys/class/drm")) -> list[AmdGpuDevice]:
    """Discover AMD GPUs under `/sys/class/drm` sorted deterministically by PCI BDF."""
    if not drm_root.is_dir():
        return []

    candidates: list[tuple[str, str, Path]] = []
    for entry in sorted(drm_root.iterdir(), key=lambda p: p.name):
        if not _CARD_DIR_RE.match(entry.name):
            continue
        device_dir = entry / "device"
        if not (device_dir / "mem_info_vram_total").is_file():
            continue
        vendor = (_read_text(device_dir / "vendor") or "").lower()
        if vendor and vendor != "0x1002":
            continue
        pci_bdf = _extract_pci_bdf(device_dir)
        candidates.append((pci_bdf, entry.name, device_dir))

    candidates.sort(key=lambda item: item[0])
    devices: list[AmdGpuDevice] = []
    for idx, (pci_bdf, card_name, device_dir) in enumerate(candidates):
        hwmon_root = device_dir / "hwmon"
        hwmon_dirs = (
            sorted(p for p in hwmon_root.iterdir() if p.name.startswith("hwmon"))
            if hwmon_root.is_dir()
            else []
        )
        hwmon_dir = hwmon_dirs[0] if hwmon_dirs else None
        vram_total = _read_int(device_dir / "mem_info_vram_total", default=0)
        label = _infer_gpu_label(device_dir, pci_bdf, vram_total, idx)
        devices.append(
            AmdGpuDevice(
                gpu_index=idx,
                card_name=card_name,
                pci_bdf=pci_bdf,
                label=label,
                device_dir=device_dir,
                hwmon_dir=hwmon_dir,
                vram_total_bytes=vram_total,
            )
        )
    return devices


def read_gpu_sample(
    dev: AmdGpuDevice,
    *,
    suite: str,
    elapsed_seconds: float,
) -> GpuSample:
    """Read current temperature, power, utilization, and VRAM telemetry for one GPU."""
    hwm = dev.hwmon_dir
    temp_edge = _read_scaled_float(hwm / "temp1_input", 1000.0) if hwm else None
    temp_junc = _read_scaled_float(hwm / "temp2_input", 1000.0) if hwm else None
    temp_mem = _read_scaled_float(hwm / "temp3_input", 1000.0) if hwm else None

    power_w = None
    if hwm:
        power_w = _read_scaled_float(hwm / "power1_average", 1_000_000.0)
        if power_w is None:
            power_w = _read_scaled_float(hwm / "power1_input", 1_000_000.0)

    fan_rpm = _read_scaled_float(hwm / "fan1_input", 1.0) if hwm else None
    sclk_mhz = _read_scaled_float(hwm / "freq1_input", 1_000_000.0) if hwm else None

    gpu_util = _read_scaled_float(dev.device_dir / "gpu_busy_percent", 1.0)
    vram_used = _read_int(dev.device_dir / "mem_info_vram_used", default=0)
    vram_total = dev.vram_total_bytes or _read_int(dev.device_dir / "mem_info_vram_total", default=0)
    vram_used_gib = round(vram_used / _GIB, 3)
    vram_util_pct = round((vram_used / vram_total) * 100.0, 2) if vram_total > 0 else 0.0

    return GpuSample(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=round(elapsed_seconds, 2),
        suite=suite,
        gpu_index=dev.gpu_index,
        pci_bdf=dev.pci_bdf,
        gpu_label=dev.label,
        temp_edge_c=temp_edge,
        temp_junc_c=temp_junc,
        temp_mem_c=temp_mem,
        power_w=power_w,
        gpu_util_pct=gpu_util,
        vram_used_bytes=vram_used,
        vram_total_bytes=vram_total,
        vram_used_gib=vram_used_gib,
        vram_util_pct=vram_util_pct,
        fan_rpm=fan_rpm,
        sclk_mhz=sclk_mhz,
    )


def _metric_stats(values: list[float | None]) -> dict[str, float] | None:
    clean = sorted(float(v) for v in values if v is not None)
    if not clean:
        return None
    rank = (len(clean) - 1) * 0.95
    lo = math.floor(rank)
    hi = math.ceil(rank)
    p95 = clean[lo] if lo == hi else (clean[lo] * (1.0 - (rank - lo)) + clean[hi] * (rank - lo))
    return {
        "min": round(clean[0], 2),
        "avg": round(sum(clean) / len(clean), 2),
        "p95": round(p95, 2),
        "max": round(clean[-1], 2),
    }


def _aggregate_gpu_group(samples: list[GpuSample]) -> dict[str, Any]:
    first = samples[0]
    return {
        "gpu_index": first.gpu_index,
        "pci_bdf": first.pci_bdf,
        "gpu_label": first.gpu_label,
        "sample_count": len(samples),
        "vram_total_gib": round(first.vram_total_bytes / _GIB, 2),
        "temp_edge_c": _metric_stats([s.temp_edge_c for s in samples]),
        "temp_junc_c": _metric_stats([s.temp_junc_c for s in samples]),
        "temp_mem_c": _metric_stats([s.temp_mem_c for s in samples]),
        "power_w": _metric_stats([s.power_w for s in samples]),
        "gpu_util_pct": _metric_stats([s.gpu_util_pct for s in samples]),
        "vram_used_gib": _metric_stats([s.vram_used_gib for s in samples]),
        "vram_util_pct": _metric_stats([s.vram_util_pct for s in samples]),
        "fan_rpm": _metric_stats([s.fan_rpm for s in samples]),
        "sclk_mhz": _metric_stats([s.sclk_mhz for s in samples]),
    }


def summarize_gpu_samples(samples: list[GpuSample]) -> dict[str, Any]:
    """Summarize GPU telemetry samples per device overall and per benchmark suite."""
    if not samples:
        return {"gpus": [], "suites": {}, "sample_count": 0}

    by_gpu: dict[int, list[GpuSample]] = {}
    by_suite_gpu: dict[str, dict[int, list[GpuSample]]] = {}
    for sample in samples:
        by_gpu.setdefault(sample.gpu_index, []).append(sample)
        by_suite_gpu.setdefault(sample.suite, {}).setdefault(sample.gpu_index, []).append(sample)

    return {
        "sample_count": len(samples),
        "gpus": [_aggregate_gpu_group(by_gpu[idx]) for idx in sorted(by_gpu)],
        "suites": {
            suite: [_aggregate_gpu_group(gpu_map[idx]) for idx in sorted(gpu_map)]
            for suite, gpu_map in by_suite_gpu.items()
        },
    }


class GpuTelemetryMonitor:
    """Background daemon polling AMD GPU sysfs telemetry and writing CSV snapshots."""

    def __init__(
        self,
        csv_path: Path | None = None,
        poll_interval_seconds: float = 1.0,
        drm_root: Path = Path("/sys/class/drm"),
    ) -> None:
        self._csv_path = csv_path
        self._poll_interval = max(0.2, poll_interval_seconds)
        self._drm_root = drm_root
        self._devices: list[AmdGpuDevice] = []
        self._samples: list[GpuSample] = []
        self._active_suite = "startup"
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0

    @property
    def devices(self) -> list[AmdGpuDevice]:
        """Return discovered AMD GPU devices."""
        return list(self._devices)

    def set_active_suite(self, suite_name: str) -> None:
        """Update the current benchmark suite label attached to telemetry samples."""
        with self._lock:
            self._active_suite = suite_name

    def _poll_once(self, csv_writer: Any | None) -> None:
        with self._lock:
            suite = self._active_suite
        elapsed = time.monotonic() - self._t0
        batch: list[GpuSample] = []
        for dev in self._devices:
            sample = read_gpu_sample(dev, suite=suite, elapsed_seconds=elapsed)
            batch.append(sample)
        with self._lock:
            self._samples.extend(batch)
            if csv_writer is not None:
                for sample in batch:
                    csv_writer.writerow(asdict(sample))

    def start(self) -> list[AmdGpuDevice]:
        """Discover GPUs and start background polling."""
        self._devices = discover_amd_gpus(self._drm_root)
        if not self._devices:
            logger.warning("No AMD DRM GPUs discovered under %s; GPU monitor disabled.", self._drm_root)
            return []

        self._stop_event.clear()
        self._t0 = time.monotonic()

        if self._csv_path is not None:
            self._csv_path.parent.mkdir(parents=True, exist_ok=True)
            with self._csv_path.open("w", encoding="utf-8", newline="") as handle:
                fieldnames = list(GpuSample.__dataclass_fields__.keys())
                csv.DictWriter(handle, fieldnames=fieldnames).writeheader()

        def _loop() -> None:
            csv_handle = None
            csv_writer = None
            try:
                if self._csv_path is not None:
                    csv_handle = self._csv_path.open("a", encoding="utf-8", newline="")
                    fieldnames = list(GpuSample.__dataclass_fields__.keys())
                    csv_writer = csv.DictWriter(csv_handle, fieldnames=fieldnames)

                while not self._stop_event.is_set():
                    self._poll_once(csv_writer)
                    if csv_handle is not None:
                        csv_handle.flush()
                    if self._stop_event.wait(self._poll_interval):
                        break
                # Capture one final reading right before shutdown
                self._poll_once(csv_writer)
                if csv_handle is not None:
                    csv_handle.flush()
            finally:
                if csv_handle is not None:
                    csv_handle.close()

        self._thread = threading.Thread(
            target=_loop,
            name="eval-pack-gpu-monitor",
            daemon=True,
        )
        self._thread.start()
        logger.info("GpuTelemetryMonitor started for %d AMD GPU(s).", len(self._devices))
        return list(self._devices)

    def stop(self) -> dict[str, Any]:
        """Stop background polling and return aggregated GPU telemetry statistics."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        with self._lock:
            samples_copy = list(self._samples)
        return summarize_gpu_samples(samples_copy)

    def __enter__(self) -> GpuTelemetryMonitor:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
