# Track C 严格实测回放核心实施计划

## Global Constraints

- Strict measured replay only; no per-MiB estimates or synthetic LRU victims.
- Ordinary policies cannot read current true quality loss; only quality_oracle may.
- Missing profile or resource transition data immediately stops replay and writes a recoverable checkpoint.
- Resume may add only unconsumed measurements; trace, policy configuration, and consumed measurements are immutable.

## Task 1: Define strict domain contracts and fixture validation

Modify `workspace/experiment/core_types.py`, `workspace/experiment/fixtures.py`; create/update tests. Define immutable Request, ProfileMeasurement, ResourceTransition, SessionState, ReplayState, ReplayEvent, ReplayOutcome, ReplayIncompleteError, MeasurementKey and validators. Measurement keys are `(session_id, turn_index, request_id, profile)`.

## Task 2: Rewrite policy interface and six policies

Create `workspace/experiment/policies/base.py` and `baselines.py`, update exports and tests. Provide PolicyContext, ProfileForecast, PolicyDecision, Policy, create_policy for full_only, exact_offload, static_lossy, uncalibrated_dynamic, utility_dynamic and quality_oracle. Ordinary contexts reject current measurements; oracle can inspect them. Persist utility lambda and count.

## Task 3: Implement strict measured session/budget replay state machine

Rewrite `workspace/experiment/replay.py` and tests. MeasuredReplayBackend indexes four-tuple keys, validates measured rows, applies only explicit measured resource transitions, preserves arrival order, and raises ReplayIncompleteError before state mutation when data is missing or ambiguous. Provide run and run_policy with global budget.

## Task 4: Add atomic checkpoint and resume

Create `workspace/experiment/checkpoint.py`, extend replay and tests. Store schema v1 JSON with trace/policy hashes, consumed measurement hashes, next arrival, full state, policy snapshot, committed outcome hash, and last failure. Atomic fsync/replace. Resume rejects changed trace/policy/consumed rows and permits only unconsumed measurements.

## Task 5: Audit migration and README

Update repository audit/tests and README. Ensure no legacy TailGuardKV imports or per-MiB fallback constants; document Track C offline measured replay, strict stopping, and checkpoint recovery.
