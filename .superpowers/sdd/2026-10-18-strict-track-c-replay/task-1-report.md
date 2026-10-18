# Task 1 Report

Implemented the strict Track C domain contracts and fixture validation.

Changes:

- Added immutable `Request`, `ProfileMeasurement`, `ResourceTransition`, `SessionState`, `ReplayState`, `ReplayEvent`, and `ReplayOutcome` dataclasses.
- Added `MeasurementKey`, `measurement_key`, and `ReplayIncompleteError`.
- Added finite/non-negative validation for measured resource, memory, byte, and latency values.
- Added `validate_requests` for strictly increasing arrivals and per-session turns.
- Added `validate_measurements` for measured-only rows and unique `(session_id, turn_index, request_id, profile)` keys.
- Preserved the existing `validate_fixture_rows` request-id duplicate check.
- Added focused contract and validator tests.
- Follow-up hardening recursively freezes nested metadata, extras, and session updates; rejects empty session IDs, bool/string numerics, invalid event indexes, invalid transitions, and malformed nested updates.

Verification:

- `PYTHONPATH=workspace python3 -m unittest workspace.tests.test_core_types workspace.tests.test_fixtures workspace.tests.test_replay workspace.tests.test_policies` passed (8 tests).
- `PYTHONPATH=workspace python3 -m py_compile workspace/experiment/core_types.py workspace/experiment/fixtures.py workspace/tests/test_core_types.py workspace/tests/test_fixtures.py` passed.
- Follow-up regression tests for deep immutability and strict type checks pass in the same unittest command.
- The host Python environment does not have `pytest` installed, so the requested pytest command could not run here.

Potential integration note: mapping fields are stored as read-only `MappingProxyType` values to uphold frozen domain objects; checkpoint serialization should convert mappings to ordinary dictionaries first.
