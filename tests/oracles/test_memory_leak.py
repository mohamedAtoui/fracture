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


def _make_leaky_snapshot() -> Snapshot:
    """Snapshot where block 2 is not accounted for in any pool."""
    return Snapshot(
        cache=CacheState(
            blocks=[Block(id=0), Block(id=1), Block(id=2)],
            block_table={"r0": [0]},
            free_block_ids={1},
        ),
        scheduler=SchedulerState(
            waiting=[],
            running=["r0"],
            requests={},
        ),
    )


class TestMemoryLeakOracle:
    def test_clean_snapshot(self, snapshot: Snapshot) -> None:
        oracle = MemoryLeakOracle()
        assert oracle.check(snapshot, StepResult()) is None

    def test_detects_leaked_blocks(self) -> None:
        oracle = MemoryLeakOracle(threshold=1)
        snap = _make_leaky_snapshot()
        finding = oracle.check(snap, StepResult())
        assert finding is not None
        assert finding.kind == FindingKind.MEMORY_LEAK
        assert "2" in finding.summary

    def test_threshold_filtering(self) -> None:
        oracle = MemoryLeakOracle(threshold=5)
        snap = _make_leaky_snapshot()
        finding = oracle.check(snap, StepResult())
        assert finding is None

    def test_reset_clears_history(self) -> None:
        oracle = MemoryLeakOracle(threshold=1)
        snap = _make_leaky_snapshot()
        oracle.check(snap, StepResult())
        assert len(oracle._history) == 1
        oracle.reset()
        assert len(oracle._history) == 0

    def test_accounts_for_prefix_cache(self) -> None:
        snap = Snapshot(
            cache=CacheState(
                blocks=[Block(id=0), Block(id=1), Block(id=2)],
                block_table={"r0": [0]},
                free_block_ids={1},
                prefix_cache={999: 2},
            ),
            scheduler=SchedulerState(waiting=[], running=["r0"], requests={}),
        )
        oracle = MemoryLeakOracle(threshold=1)
        assert oracle.check(snap, StepResult()) is None
