"""Tests for the MemoryLeakOracle."""

from __future__ import annotations

from fracture.oracles.memory_leak import MemoryLeakOracle
from fracture.oracles.oracle import FindingKind, StepResult
from fracture.snapshot import (
    Block,
    CacheState,
    SchedulerState,
    Snapshot,
)


def _make_before_snapshot() -> Snapshot:
    """Snapshot representing the state before the step."""
    return Snapshot(
        cache=CacheState(
            blocks=[Block(id=0), Block(id=1), Block(id=2)],
            block_table={"r0": [0]},
            free_block_ids={1, 2},
        ),
        scheduler=SchedulerState(waiting=[], running=["r0"], requests={}),
    )


def _make_leaky_post_step() -> Snapshot:
    """Post-step snapshot where block 2 has leaked out of all pools."""
    return Snapshot(
        cache=CacheState(
            blocks=[Block(id=0), Block(id=1), Block(id=2)],
            block_table={"r0": [0]},
            free_block_ids={1},
            # Block 2 is neither free, allocated, nor in prefix cache
        ),
        scheduler=SchedulerState(waiting=[], running=["r0"], requests={}),
    )


class TestMemoryLeakOracle:
    def test_clean_snapshot(self, snapshot: Snapshot) -> None:
        oracle = MemoryLeakOracle()
        result = StepResult(snapshot_after=snapshot)
        assert oracle.check(snapshot, result) is None

    def test_no_snapshot_after_returns_none(self) -> None:
        oracle = MemoryLeakOracle(threshold=1)
        snap = _make_before_snapshot()
        assert oracle.check(snap, StepResult()) is None

    def test_detects_leaked_blocks(self) -> None:
        oracle = MemoryLeakOracle(threshold=1)
        before = _make_before_snapshot()
        post_step = _make_leaky_post_step()
        finding = oracle.check(before, StepResult(snapshot_after=post_step))
        assert finding is not None
        assert finding.kind == FindingKind.MEMORY_LEAK
        assert "2" in finding.summary

    def test_threshold_filtering(self) -> None:
        oracle = MemoryLeakOracle(threshold=5)
        before = _make_before_snapshot()
        post_step = _make_leaky_post_step()
        finding = oracle.check(before, StepResult(snapshot_after=post_step))
        assert finding is None

    def test_reset_clears_history(self) -> None:
        oracle = MemoryLeakOracle(threshold=1)
        before = _make_before_snapshot()
        post_step = _make_leaky_post_step()
        oracle.check(before, StepResult(snapshot_after=post_step))
        assert len(oracle._history) == 1
        oracle.reset()
        assert len(oracle._history) == 0

    def test_accounts_for_prefix_cache(self) -> None:
        before = _make_before_snapshot()
        # Post-step snapshot where block 2 is in prefix cache
        post_step = Snapshot(
            cache=CacheState(
                blocks=[Block(id=0), Block(id=1), Block(id=2)],
                block_table={"r0": [0]},
                free_block_ids={1},
                prefix_cache={999: 2},
            ),
            scheduler=SchedulerState(waiting=[], running=["r0"], requests={}),
        )
        oracle = MemoryLeakOracle(threshold=1)
        assert oracle.check(before, StepResult(snapshot_after=post_step)) is None
