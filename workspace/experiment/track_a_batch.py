from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from .track_a_config import load_batch_config
from .track_a_state import atomic_json, build_task_plan


def init_batch(batch_dir: Path, stage: str, project_started_at: str | None = None) -> dict:
    if batch_dir.exists() and any(batch_dir.iterdir()):
        raise ValueError(f"batch directory already exists and is non-empty: {batch_dir}")
    started = dt.datetime.fromisoformat((project_started_at or dt.datetime.now(dt.timezone.utc).isoformat()).replace("Z", "+00:00"))
    deadline = started + dt.timedelta(days=14)
    batch_dir.mkdir(parents=True, exist_ok=True)
    payload = {"batch_id": batch_dir.name, "stage": stage, "status": "draft", "project_started_at": started.isoformat(), "created_at": dt.datetime.now(dt.timezone.utc).isoformat(), "deadline_utc": deadline.isoformat()}
    atomic_json(batch_dir / "batch.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("init", "preflight", "prepare", "verify_profiles", "calibrate", "freeze", "run", "analyze", "archive"))
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--stage", default="small")
    parser.add_argument("--project-started-at")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--phase")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "init":
        result = init_batch(args.batch, args.stage, args.project_started_at)
    else:
        if not (args.batch / "batch.json").exists():
            raise SystemExit(2)
        batch = json.loads((args.batch / "batch.json").read_text(encoding="utf-8"))
        batch["last_command"] = args.command
        if args.command == "run" and args.phase:
            batch["last_phase"] = args.phase
        if args.command in {"preflight", "prepare", "verify_profiles", "calibrate", "freeze", "run", "analyze", "archive"}:
            batch["status"] = {"preflight": "draft", "prepare": "prepared", "verify_profiles": "verified", "calibrate": "calibrated", "freeze": "frozen", "run": "running", "analyze": "analyzed", "archive": "archived"}[args.command]
        atomic_json(args.batch / "batch.json", batch)
        result = batch
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
