"""Tests for the InvariantOracle."""

from __future__ import annotations

from fracture.oracles.invariant import InvariantOracle
from fracture.oracles.oracle import FindingKind, Severity, StepResult, Violation
from fracture.snapshot import (
    Block,
    CacheState,
    SchedulerState,
    Snapshot,
)


class TestInvariantOracle:
    def test_clean_snapshot(self, snapshot: Snapshot) -> None:
        oracle = InvariantOracle()
        result = StepResult(snapshot_after=snapshot)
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
        finding = oracle.check(snap, StepResult(snapshot_after=snap))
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
        finding = oracle.check(snap, StepResult(snapshot_after=snap))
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
        finding = oracle.check(snap, StepResult(snapshot_after=snap))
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
        finding = oracle.check(snap, StepResult(snapshot_after=snap))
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
            check_cow_invariant=False,
            check_duplicate_queue=False,
            check_status_queue=False,
            check_block_table_sync=False,
            check_speculative=False,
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
        finding = oracle.check(snap, StepResult(snapshot_after=snap))
        assert finding is None

    def test_no_snapshot_after_no_finding(self) -> None:
        """Without a post-step snapshot, only engine violations are checked."""
        oracle = InvariantOracle()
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
        # No snapshot_after, no engine violations → no finding
        finding = oracle.check(snap, StepResult())
        assert finding is None

    def test_post_step_checked_not_pre_step(self) -> None:
        """Verify that the oracle checks post-step state, not pre-step."""
        oracle = InvariantOracle()
        # Pre-step (mutated) snapshot has violations
        mutated = Snapshot(
            cache=CacheState(
                blocks=[Block(id=0), Block(id=1)],
                block_table={"r1": [0]},
                free_block_ids={0, 1},  # overlap with allocated
            ),
            scheduler=SchedulerState(waiting=[], running=[], requests={}),
        )
        # Post-step snapshot is fully clean (no block table refs to
        # unknown requests, no overlaps)
        clean_post = Snapshot(
            cache=CacheState(
                blocks=[Block(id=0), Block(id=1)],
                block_table={},
                free_block_ids={0, 1},
            ),
            scheduler=SchedulerState(waiting=[], running=[], requests={}),
        )
        result = StepResult(snapshot_after=clean_post)
        # Should NOT find violations since post-step is clean
        finding = oracle.check(mutated, result)
        assert finding is None
