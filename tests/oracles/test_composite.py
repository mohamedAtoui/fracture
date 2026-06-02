"""Tests for CompositeOracle."""

from __future__ import annotations

from fracture.oracles.crash import CrashOracle
from fracture.oracles.invariant import InvariantOracle
from fracture.oracles.oracle import CompositeOracle, FindingKind, StepResult
from fracture.snapshot import (
    Block,
    CacheState,
    SchedulerState,
    Snapshot,
)


class TestCompositeOracle:
    def test_returns_first_finding(self, snapshot: Snapshot) -> None:
        composite = CompositeOracle([CrashOracle(), InvariantOracle()])
        result = StepResult(crashed=True, exception=RuntimeError("boom"))
        finding = composite.check(snapshot, result)

        assert finding is not None
        assert finding.kind == FindingKind.CRASH

    def test_returns_none_when_clean(self, snapshot: Snapshot) -> None:
        composite = CompositeOracle([CrashOracle(), InvariantOracle()])
        result = StepResult()
        assert composite.check(snapshot, result) is None

    def test_check_all(self, snapshot: Snapshot) -> None:
        snap = Snapshot(
            cache=CacheState(
                blocks=[Block(id=0)],
                block_table={"r1": [0]},
                free_block_ids={0},
            ),
            scheduler=SchedulerState(waiting=[], running=[], requests={}),
        )
        # Provide snapshot_after so InvariantOracle can check post-step state
        result = StepResult(
            crashed=True,
            exception=RuntimeError("crash"),
            snapshot_after=snap,
        )
        composite = CompositeOracle([CrashOracle(), InvariantOracle()])
        findings = composite.check_all(snap, result)
        assert len(findings) == 2
        kinds = {f.kind for f in findings}
        assert FindingKind.CRASH in kinds
        assert FindingKind.INVARIANT_VIOLATION in kinds

    def test_auto_name(self) -> None:
        composite = CompositeOracle([CrashOracle(), InvariantOracle()])
        assert composite.name == "crash | invariant"
