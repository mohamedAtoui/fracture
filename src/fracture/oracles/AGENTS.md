# Oracles Module Rules

## Ownership

- The `Oracle` protocol, `CompositeOracle`, and all finding/violation types (`Finding`, `Violation`, `StepResult`, `Severity`, `FindingKind`) live in `oracle.py`.
- Each detection strategy gets its own file named after what it detects: `crash.py`, `invariant.py`, `output.py`, `scheduling.py`, `accounting.py`, `memory_leak.py`, `distributed.py`.

## Adding a New Oracle

1. Create a new file named after the bug class being detected (e.g. `hang.py`, `memory_leak.py`).
2. Import the oracle types from `fracture.oracles.oracle` and snapshot types from `fracture.snapshot`.
3. Implement a `@dataclass` with a `name: str` field and a `check(self, before: Snapshot, after: StepResult) -> Finding | None` method.
4. Return `None` if no bug is found, or a `Finding` with an appropriate `FindingKind` and `Severity`.
5. Re-export from `__init__.py`.

## Rules

- No `Any` -- use `Metadata` from `fracture.snapshot` for dict fields, concrete types elsewhere.
- No imports from `fracture.types`, `fracture.interfaces`, or `fracture.errors` -- those files do not exist.
- Oracles must be stateless between calls to `check()`.
