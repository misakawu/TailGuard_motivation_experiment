from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .ppl import aggregate_ppl
from .quality_metrics import score_answers


def _read_rows(batch_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((batch_dir / "raw").rglob("*.ndjson")) if (batch_dir / "raw").exists() else []:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict):
                    rows.append(value)
    return rows


def analyze_batch(batch_dir: Path) -> dict[str, Any]:
    rows = _read_rows(batch_dir)
    summary: dict[str, Any] = {"profiles": {}, "row_count": len(rows), "stage": None, "ppl_complete": True}
    batch_path = batch_dir / "batch.json"
    if batch_path.exists():
        summary["stage"] = json.loads(batch_path.read_text(encoding="utf-8")).get("stage")
    profiles = sorted({str(row["profile"]) for row in rows if row.get("profile")})
    for profile in profiles:
        ppl_rows = [row for row in rows if row.get("profile") == profile and (row.get("record_kind") == "ppl_result" or "nll_sum" in row)]
        targets = [row.get("target_id", row.get("sample_id")) for row in ppl_rows]
        duplicate = len(targets) != len(set(targets))
        if duplicate:
            raise ValueError(f"duplicate target for profile {profile}")
        ppl = aggregate_ppl(ppl_rows)
        qa_rows = [row for row in rows if row.get("profile") == profile and row.get("record_kind") in {None, "inference_result"}]
        scored = []
        for row in qa_rows:
            if row.get("failure_type") or row.get("ok") is False:
                scored.append({"exact_match": 0.0, "token_f1": 0.0})
            else:
                refs = row.get("reference_answers") or [row.get("reference_answer", "")]
                scored.append(score_answers(str(row.get("output_text", "")), [str(ref) for ref in refs]))
        summary["profiles"][profile] = {"ppl": ppl, "qa": {"count": len(qa_rows), "scores": scored, "failure_count": sum(1 for row in qa_rows if row.get("failure_type") or row.get("ok") is False)}}
        if ppl_rows and ppl["usable_sample_count"] != len(ppl_rows):
            summary["ppl_complete"] = False
    output = batch_dir / "analysis" / "v1" / "summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return summary


def acceptance_report(batch_dir: Path, summary: dict[str, Any]) -> dict[str, Any]:
    batch = json.loads((batch_dir / "batch.json").read_text(encoding="utf-8")) if (batch_dir / "batch.json").exists() else {}
    small = batch.get("stage", "small") == "small"
    report = {"measurement_valid": bool(summary.get("profiles")), "experiment_complete_small": bool(small and summary.get("ppl_complete", False)), "experiment_complete_full": bool(not small and summary.get("ppl_complete", False)), "profile_budgets": {}}
    output = batch_dir / "analysis" / "v1" / "acceptance.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return report
