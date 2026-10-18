# Task 3 Report

Implemented the strict measured replay state machine.

Changes:

- `MeasuredReplayBackend` validates measured rows and indexes them by `(session_id, turn_index, request_id, profile)`.
- Strict replay is enabled when `global_budget_mib` is supplied. Requests are validated in arrival order, policy contexts contain forecasts only, and quality oracle contexts receive current measurements.
- Missing selected rows, missing resource transitions, ambiguous transition fields, resident-before mismatches, unknown affected sessions, and unmarked cross-session preemption raise `ReplayIncompleteError` before committing state.
- Session resident and cumulative values, cross-session updates, explicit restore/recompute/offload/preempt/reject events, and global resident memory are copied from measured transitions. The budget never selects a victim or derives a resource action.
- Preserved the original scaffold's fixed-profile and positional compatibility path when no budget is supplied; strict callers receive `ReplayOutcome` values.
- Added focused tests for four-tuple isolation, missing-data non-mutation, missing transitions, and affected-session identity.
- Follow-up hardening restores policy state after a failed selection without checkpoint, preserves forecasts while applying predicted-loss overrides, rejects empty affected-session lists for preemption, and rejects conflicting top-level versus session update values.

Verification:

- `PYTHONPATH=workspace python3 -m unittest discover -s workspace/tests -p 'test_*.py' -v` passed (55 tests).
- `PYTHONPATH=workspace python3 -m py_compile workspace/experiment/replay.py workspace/tests/test_replay_state.py` passed.
- `git diff --check` passed.
