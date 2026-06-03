"""Crash oracle: detects when an engine step raises an exception."""

from __future__ import annotations

from dataclasses import dataclass

from fracture.oracles.oracle import Finding, FindingKind, Severity, StepResult
from fracture.snapshot import Snapshot


@dataclass
class CrashOracle:
    """Detect engine crashes from mutated state.

    Reports a finding whenever ``StepResult.crashed`` is True, meaning
    the engine raised an unhandled exception during a scheduler step.
    """

    name: str = "crash"

    def check(self, before: Snapshot, after: StepResult) -> Finding | None:
        if not after.crashed:
            return None

        exc = after.exception
        exc_type = type(exc).__name__ if exc else "Unknown"
        exc_msg = str(exc)[:200] if exc else ""
        if exc_msg:
            summary = f"Engine crashed with {exc_type}: {exc_msg}"
        else:
            summary = f"Engine crashed with {exc_type}"

        return Finding(
            kind=FindingKind.CRASH,
            severity=Severity.CRITICAL,
            summary=summary,
            oracle_name=self.name,
            signature=f"crash:{exc_type}",
            snapshot_before=before,
            step_result=after,
            mutation_details={"exception_type": exc_type, "exception_message": exc_msg},
        )
