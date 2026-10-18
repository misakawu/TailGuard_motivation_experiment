# Task 2 Report

Implemented the strict Track C policy protocol and six baseline policies.

Changes:

- Added immutable `PolicyContext`, `ProfileForecast`, and `PolicyDecision` types.
- Added the `Policy` interface with `choose`, `snapshot`, and `restore`.
- Added `full_only`, `exact_offload`, `static_lossy`, `uncalibrated_dynamic`, `utility_dynamic`, and `quality_oracle` through `create_policy`.
- Ordinary policy decisions reject contexts carrying current measurements with `PermissionError`; only `quality_oracle` reads measured quality and TTFT.
- `utility_dynamic` applies budget-aware normalized TTFT/KV scoring and persists its lambda and decision count.
- Budget feasibility compares each forecast's absolute resident KV amount with the global budget; it does not add the already resident amount a second time.
- Kept the initial positional policy call shape as a compatibility adapter for the existing scaffold tests; new replay code should pass `PolicyContext` and receive `PolicyDecision`.

Verification:

- `PYTHONPATH=workspace python3 -m unittest workspace.tests.test_policies workspace.tests.test_replay -v` passed (11 tests).
- `python3 -m py_compile workspace/experiment/policies/base.py workspace/experiment/policies/baselines.py` passed.
- Regression coverage includes utility decisions with nonzero existing resident KV.

Commit: `0d8482c Add strict Track C baseline policies`
