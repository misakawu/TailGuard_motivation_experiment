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
_GPU = re.compile(r"GR3D_FREQ\s+(\d+)%@?(\d+)?")
_CPU = re.compile(r"CPU\s+\[([^]]+)\]")
_TEMP = re.compile(r"(?:GPU|Tdiode|thermal[^ ]*)@?(\d+(?:\.\d+)?)C", re.I)
_POWER = re.compile(r"(?:VDD_IN|POM_5V_IN)\s+(\d+)mW", re.I)


class MonitorConfig:
    def __init__(self, interval_ms: int = 1000, boundary_only: bool = False):
        if interval_ms not in {500, 1000, 2000}:
            raise ValueError("interval_ms must be 500, 1000, or 2000")
        self.interval_ms = interval_ms
        self.boundary_only = boundary_only


def swap_used_delta_kib(before: dict[str, int], after: dict[str, int]) -> int:
    """Return positive swap growth using SwapUsed, preserving v2's swap_free delta elsewhere."""
    return (int(after.get("swap_total_kib", 0)) - int(after.get("swap_free_kib", 0))) - (int(before.get("swap_total_kib", 0)) - int(before.get("swap_free_kib", 0)))


def mark_boundary_observations(summary: dict[str, Any], *, sampling_mode: str) -> dict[str, Any]:
    result = dict(summary)
    result["sampling_mode"] = sampling_mode
    if sampling_mode == "boundary":
        result["peak_memory_kind"] = "observed_boundary_max"
        result["peak_ram_is_system_peak"] = False
    else:
        result["peak_memory_kind"] = "sampled_peak"
        result["peak_ram_is_system_peak"] = True
    return result


def parse_tegrastats(line: str) -> dict[str, Any]:
    matches = {match[0]: match for match in _MEMORY.findall(line)}
    if "RAM" not in matches or "SWAP" not in matches:
        raise ValueError(f"malformed tegrastats line: {line.strip()}")

    def as_mib(name: str, index: int) -> int:
        unit = matches[name][3]
        scale = 1024 if unit == "GB" else 1
        return int(matches[name][index]) * scale

    gpu_match = _GPU.search(line)
    cpu_match = _CPU.search(line)
    cpu_util = None
    cpu_freq = None
    if cpu_match:
        values = [part for part in cpu_match.group(1).split(",") if part and part.lower() != "off"]
        parsed = [re.match(r"(\d+)%@?(\d+)?", part) for part in values]
        parsed = [item for item in parsed if item]
        if parsed:
            cpu_util = sum(int(item.group(1)) for item in parsed) / len(parsed)
            frequencies = [int(item.group(2)) for item in parsed if item.group(2)]
            cpu_freq = max(frequencies) if frequencies else None
    temp = _TEMP.search(line)
    power = _POWER.search(line)
    return {
        "ram_used_mib": as_mib("RAM", 1),
        "ram_total_mib": as_mib("RAM", 2),
        "swap_used_mib": as_mib("SWAP", 1),
        "swap_total_mib": as_mib("SWAP", 2),
        "gpu_utilization_percent": int(gpu_match.group(1)) if gpu_match else None,
        "gpu_frequency_mhz": int(gpu_match.group(2)) if gpu_match and gpu_match.group(2) else None,
        "cpu_utilization_percent": cpu_util,
        "cpu_frequency_mhz": cpu_freq,
        "temperature_c": float(temp.group(1)) if temp else None,
        "power_mw": int(power.group(1)) if power else None,
        "raw_line": line.rstrip("\n"),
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
        return {
            "available": False, "unavailable_reason": "no_samples_in_request_window",
            "sample_count": 0, "peak_ram_used_mib": None, "peak_process_rss_kib": None,
            "min_mem_available_kib": None, "swap_delta_kib": None,
            "peak_temperature_c": None, "event_counts": {}, "failure_types": [],
            "memory_before": None, "memory_peak": None, "memory_after": None,
            "rss_before": None, "rss_peak": None, "rss_after": None,
            "swap_before": None, "swap_after": None, "temperature_peak": None,
        }
    events: Counter[str] = Counter()
    for index, sample in enumerate(selected):
        counts = sample.get("event_counts", {})
        if sample.get("event_semantics") == "cumulative" and index:
            previous = selected[index - 1].get("event_counts", {})
            counts = {name: max(0, value - previous.get(name, 0)) for name, value in counts.items()}
        events.update(counts)
    first, last = selected[0], selected[-1]
    def values(name: str):
        return [sample[name] for sample in selected if isinstance(sample.get(name), (int, float))]
    temperatures = [sample.get("tegrastats", {}).get("temperature_c") for sample in selected]
    temperatures = [value for value in temperatures if isinstance(value, (int, float))]
    return {
        "available": True,
        "sample_count": len(selected),
        "peak_ram_used_mib": max(sample["ram_used_mib"] for sample in selected),
        "peak_process_rss_kib": max(sample["process_rss_kib"] for sample in selected),
        "min_mem_available_kib": min(values("mem_available_kib")) if values("mem_available_kib") else None,
        "swap_delta_kib": (last.get("swap_free_kib") - first.get("swap_free_kib")) if isinstance(last.get("swap_free_kib"), (int, float)) and isinstance(first.get("swap_free_kib"), (int, float)) else None,
        "peak_temperature_c": max(temperatures) if temperatures else None,
        "temperature_peak": max(temperatures) if temperatures else None,
        "memory_before": first.get("ram_used_mib"),
        "memory_peak": max(sample["ram_used_mib"] for sample in selected),
        "memory_after": last.get("ram_used_mib"),
        "rss_before": first.get("process_rss_kib"),
        "rss_peak": max(sample["process_rss_kib"] for sample in selected),
        "rss_after": last.get("process_rss_kib"),
        "swap_before": first.get("swap_free_kib"),
        "swap_after": last.get("swap_free_kib"),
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
    config: MonitorConfig | None = None,
) -> None:
    config = config or MonitorConfig()
    process = subprocess.Popen(
        [tegrastats, "--interval", str(config.interval_ms)], stdout=subprocess.PIPE,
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
