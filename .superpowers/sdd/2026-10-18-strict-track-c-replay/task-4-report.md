# Task 4 Report: Atomic checkpoint and resume

Implemented resumable strict replay.

Changes:

- Added `workspace/experiment/checkpoint.py` with schema v1 JSON checkpoints,
  canonical SHA-256 hashes, full replay state and committed outcomes, policy
  snapshots, consumed measurement hashes, and the latest failure record.
- Checkpoint writes use a same-directory temporary file, flush and fsync, then
  atomic `Path.replace()`; directory fsync is attempted where supported.
- Extended `MeasuredReplayBackend.run_policy()` with `checkpoint_store` and
  `resume`. Each successful request is committed before the next request is
  selected. Missing or invalid measured transitions save the committed prefix,
  preserve the pre-request policy snapshot, and re-raise `ReplayIncompleteError`.
- Resume validates the trace hash, policy configuration hash, every consumed
  measurement hash, and committed outcome hash. New rows for unconsumed keys
  are allowed; changed or removed consumed rows are rejected.
- Added focused checkpoint tests for interruption, equivalent resume, and
  trace/policy/consumed-row mismatch rejection.

Verification:

- `PYTHONPATH=workspace python -m unittest discover -s workspace/tests -p 'test_*.py' -v` passed (58 tests).
- `PYTHONPATH=workspace python -m py_compile workspace/experiment/checkpoint.py workspace/experiment/replay.py workspace/tests/test_replay_checkpoint.py` passed.
- `git diff --check` passed.
- `PYTHONPATH=workspace python -m pytest ...` could not run because pytest is not installed in the active Python environment.
