from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .schema import append_ndjson


_MEMORY = re.compile(r"(RAM|SWAP)\s+(\d+)/(\d+)(MB|GB)")
_GPU = re.compile(r"GR3D_FREQ\s+(\d+)%")


def parse_tegrastats(line: str) -> dict[str, Any]:
    matches = {match[0]: match for match in _MEMORY.findall(line)}
    if "RAM" not in matches or "SWAP" not in matches:
        raise ValueError(f"malformed tegrastats line: {line.strip()}")

    def as_mib(name: str, index: int) -> int:
        unit = matches[name][3]
        scale = 1024 if unit == "GB" else 1
        return int(matches[name][index]) * scale

    gpu_match = _GPU.search(line)
    return {
        "ram_used_mib": as_mib("RAM", 1),
        "ram_total_mib": as_mib("RAM", 2),
        "swap_used_mib": as_mib("SWAP", 1),
        "swap_total_mib": as_mib("SWAP", 2),
        "gpu_utilization_percent": int(gpu_match.group(1)) if gpu_match else None,
    }


def _read_meminfo(path: Path) -> dict[str, int]:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition(":")
        if key in {"MemAvailable", "SwapTotal", "SwapFree"}:
            values[key] = int(value.strip().split()[0])
    if set(values) != {"MemAvailable", "SwapTotal", "SwapFree"}:
        raise ValueError(f"missing memory fields in {path}")
    return values


def sample_process(pid: int, *, proc_root: Path = Path("/proc")) -> dict[str, int]:
    status_path = proc_root / str(pid) / "status"
    try:
        lines = status_path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError as exc:
        raise ProcessLookupError(f"target process {pid} is missing") from exc
    for line in lines:
        if line.startswith("VmRSS:"):
            return {"process_rss_kib": int(line.split()[1])}
    raise ValueError(f"VmRSS missing for target process {pid}")


def sample_system(
    pid: int,
    tegrastats_line: str,
    *,
    proc_root: Path = Path("/proc"),
    meminfo_path: Path = Path("/proc/meminfo"),
    monotonic_ns=time.monotonic_ns,
    event_counts: dict[str, int] | None = None,
    failure_type: str | None = None,
) -> dict[str, Any]:
    tegra = parse_tegrastats(tegrastats_line)
    memory = _read_meminfo(meminfo_path)
    process = sample_process(pid, proc_root=proc_root)
    return {
        "schema_version": 1,
        "timestamp_monotonic_ns": monotonic_ns(),
        "ram_used_mib": tegra["ram_used_mib"],
        "ram_total_mib": tegra["ram_total_mib"],
        "tegrastats": tegra,
        "mem_available_kib": memory["MemAvailable"],
        "swap_total_kib": memory["SwapTotal"],
        "swap_free_kib": memory["SwapFree"],
        "process_rss_kib": process["process_rss_kib"],
        "event_counts": dict(event_counts or {}),
        "failure_type": failure_type,
    }


def aggregate_request_window(
    samples: Iterable[dict[str, Any]], start_monotonic_ns: int, end_monotonic_ns: int
) -> dict[str, Any]:
    selected = [
        sample for sample in samples
        if start_monotonic_ns <= sample["timestamp_monotonic_ns"] <= end_monotonic_ns
    ]
    if not selected:
        raise ValueError("request window contains no system samples")
    events: Counter[str] = Counter()
    for sample in selected:
        events.update(sample.get("event_counts", {}))
    return {
        "sample_count": len(selected),
        "peak_ram_used_mib": max(sample["ram_used_mib"] for sample in selected),
        "peak_process_rss_kib": max(sample["process_rss_kib"] for sample in selected),
        "min_mem_available_kib": min(sample["mem_available_kib"] for sample in selected if "mem_available_kib" in sample),
        "event_counts": dict(events),
        "failure_types": sorted({sample["failure_type"] for sample in selected if sample.get("failure_type")}),
    }


def monitor_tegrastats(
    pid: int,
    output: Path,
    *,
    tegrastats: str = "/usr/bin/tegrastats",
    proc_root: Path = Path("/proc"),
    meminfo_path: Path = Path("/proc/meminfo"),
) -> None:
    process = subprocess.Popen(
        [tegrastats, "--interval", "1000"], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True,
    )
    try:
        assert process.stdout is not None
        for line in process.stdout:
            row = sample_system(pid, line, proc_root=proc_root, meminfo_path=meminfo_path)
            append_ndjson(output, "system_sample", row)
    finally:
        process.terminate()
        process.wait(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tegrastats", default="/usr/bin/tegrastats")
    args = parser.parse_args()
    monitor_tegrastats(args.pid, args.output, tegrastats=args.tegrastats)


if __name__ == "__main__":
    main()
