"""Tests for the CrashOracle."""

from __future__ import annotations

from fracture.oracles.crash import CrashOracle
from fracture.oracles.oracle import FindingKind, Severity, StepResult
from fracture.snapshot import Snapshot


class TestCrashOracle:
    def test_detects_crash(self, snapshot: Snapshot) -> None:
        oracle = CrashOracle()
        result = StepResult(crashed=True, exception=RuntimeError("segfault"))
        finding = oracle.check(snapshot, result)

        assert finding is not None
        assert finding.kind == FindingKind.CRASH
        assert finding.severity == Severity.CRITICAL
        assert "RuntimeError" in finding.summary
        assert "segfault" in finding.summary

    def test_clean_step(self, snapshot: Snapshot) -> None:
        oracle = CrashOracle()
        result = StepResult(crashed=False)
        assert oracle.check(snapshot, result) is None

    def test_crash_without_exception(self, snapshot: Snapshot) -> None:
        oracle = CrashOracle()
        result = StepResult(crashed=True, exception=None)
        finding = oracle.check(snapshot, result)
        assert finding is not None
        assert "Unknown" in finding.summary
