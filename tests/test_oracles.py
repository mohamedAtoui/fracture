"""Tests for oracle implementations on synthetic step results."""

from __future__ import annotations

from fracture.interfaces import CompositeOracle
from fracture.oracles.crash import CrashOracle
from fracture.oracles.invariant import InvariantOracle
from fracture.oracles.output import OutputDivergenceOracle
from fracture.types import (
    Block,
    CacheState,
    FindingKind,
    SchedulerState,
    Severity,
    Snapshot,
    StepResult,
    Violation,
)

from .conftest import make_snapshot


def _minimal_snapshot(**overrides: object) -> Snapshot:
    return make_snapshot()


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


class TestInvariantOracle:
    def test_clean_snapshot(self, snapshot: Snapshot) -> None:
        oracle = InvariantOracle()
        result = StepResult()
        finding = oracle.check(snapshot, result)
        assert finding is None

    def test_free_allocated_overlap(self) -> None:
        oracle = InvariantOracle()
        snap = Snapshot(
            cache=CacheState(
                blocks=[Block(id=0), Block(id=1)],
                block_table={"r1": [0]},
                free_block_ids={0, 1},
            ),
            scheduler=SchedulerState(waiting=[], running=[], requests={}),
        )
        finding = oracle.check(snap, StepResult())
        assert finding is not None
        assert finding.kind == FindingKind.INVARIANT_VIOLATION
        assert finding.severity == Severity.HIGH

    def test_negative_ref_count(self) -> None:
        oracle = InvariantOracle()
        snap = Snapshot(
            cache=CacheState(
                blocks=[Block(id=0, ref_count=-1)],
                block_table={},
                free_block_ids={0},
            ),
            scheduler=SchedulerState(waiting=[], running=[], requests={}),
        )
        finding = oracle.check(snap, StepResult())
        assert finding is not None
        assert "negative" in finding.summary.lower()

    def test_invalid_prefix_cache(self) -> None:
        oracle = InvariantOracle()
        snap = Snapshot(
            cache=CacheState(
                blocks=[Block(id=0)],
                block_table={},
                free_block_ids={0},
                prefix_cache={999: 42},
            ),
            scheduler=SchedulerState(waiting=[], running=[], requests={}),
        )
        finding = oracle.check(snap, StepResult())
        assert finding is not None
        assert "does not exist" in finding.summary

    def test_orphaned_request(self) -> None:
        oracle = InvariantOracle()
        snap = Snapshot(
            cache=CacheState(blocks=[], block_table={}, free_block_ids=set()),
            scheduler=SchedulerState(
                waiting=["ghost_req"],
                running=[],
                requests={},
            ),
        )
        finding = oracle.check(snap, StepResult())
        assert finding is not None
        assert "ghost_req" in finding.summary

    def test_engine_violations_included(self, snapshot: Snapshot) -> None:
        oracle = InvariantOracle()
        result = StepResult(
            violations=[
                Violation(invariant="test", detail="engine says bad", severity=Severity.CRITICAL)
            ]
        )
        finding = oracle.check(snapshot, result)
        assert finding is not None
        assert "engine says bad" in finding.summary

    def test_selective_checks(self) -> None:
        oracle = InvariantOracle(
            check_block_accounting=False,
            check_prefix_integrity=False,
            check_ref_counts=False,
            check_scheduler_consistency=False,
        )
        snap = Snapshot(
            cache=CacheState(
                blocks=[Block(id=0, ref_count=-5)],
                block_table={"r1": [0]},
                free_block_ids={0},
            ),
            scheduler=SchedulerState(
                waiting=["missing"],
                running=[],
                requests={},
            ),
        )
        finding = oracle.check(snap, StepResult())
        assert finding is None


class TestOutputDivergenceOracle:
    def test_detects_divergence(self, snapshot: Snapshot) -> None:
        snapshot.engine_specific["baseline_output"] = [[1, 2, 3], [4, 5, 6]]
        oracle = OutputDivergenceOracle()
        result = StepResult(output_tokens=[[1, 2, 99], [4, 5, 6]])
        finding = oracle.check(snapshot, result)

        assert finding is not None
        assert finding.kind == FindingKind.OUTPUT_DIVERGENCE
        assert finding.mutation_details["divergent_requests"] == 1

    def test_no_divergence(self, snapshot: Snapshot) -> None:
        snapshot.engine_specific["baseline_output"] = [[1, 2, 3]]
        oracle = OutputDivergenceOracle()
        result = StepResult(output_tokens=[[1, 2, 3]])
        assert oracle.check(snapshot, result) is None

    def test_no_baseline(self, snapshot: Snapshot) -> None:
        oracle = OutputDivergenceOracle()
        result = StepResult(output_tokens=[[1, 2, 3]])
        assert oracle.check(snapshot, result) is None

    def test_no_output(self, snapshot: Snapshot) -> None:
        snapshot.engine_specific["baseline_output"] = [[1, 2, 3]]
        oracle = OutputDivergenceOracle()
        result = StepResult(output_tokens=None)
        assert oracle.check(snapshot, result) is None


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
        result = StepResult(crashed=True, exception=RuntimeError("crash"))
        composite = CompositeOracle([CrashOracle(), InvariantOracle()])
        findings = composite.check_all(snap, result)
        assert len(findings) == 2
        kinds = {f.kind for f in findings}
        assert FindingKind.CRASH in kinds
        assert FindingKind.INVARIANT_VIOLATION in kinds

    def test_auto_name(self) -> None:
        composite = CompositeOracle([CrashOracle(), InvariantOracle()])
        assert composite.name == "crash | invariant"
