"""Tests for distributed and disaggregated serving mutators."""

from __future__ import annotations

from random import Random

from fracture.mutators.distributed.transfer import (
    ChunkPlanMismatchMutator,
    RankCacheDivergenceMutator,
    SchedulerHangMutator,
    SharedMemoryRaceMutator,
    StagingRingLeakMutator,
    TransferCorruptionMutator,
)
from fracture.snapshot import Snapshot
from tests.conftest import make_snapshot

RNG = Random(42)


class TestRankCacheDivergenceMutator:
    def test_adds_divergent_blocks(self, distributed_snapshot: Snapshot) -> None:
        mutator = RankCacheDivergenceMutator()
        mutator.mutate(distributed_snapshot, RNG)
        assert distributed_snapshot.distributed is not None
        total_divergent = sum(
            len(blocks)
            for blocks in distributed_snapshot.distributed.rank_cache_divergence.values()
        )
        assert total_divergent > 0

    def test_creates_distributed_state(self, snapshot: Snapshot) -> None:
        assert snapshot.distributed is None
        mutator = RankCacheDivergenceMutator()
        mutator.mutate(snapshot, RNG)
        assert snapshot.distributed is not None

    def test_noop_empty(self, empty_snapshot: Snapshot) -> None:
        mutator = RankCacheDivergenceMutator()
        mutator.mutate(empty_snapshot, RNG)


class TestSharedMemoryRaceMutator:
    def test_adds_committed_transfer(self, distributed_snapshot: Snapshot) -> None:
        mutator = SharedMemoryRaceMutator()
        mutator.mutate(distributed_snapshot, RNG)
        assert distributed_snapshot.distributed is not None
        committed = [
            t for t in distributed_snapshot.distributed.pending_transfers if t.is_committed
        ]
        assert committed


class TestSchedulerHangMutator:
    def test_fills_running_queue(self, distributed_snapshot: Snapshot) -> None:
        original_running = len(distributed_snapshot.scheduler.running)
        mutator = SchedulerHangMutator(fill_count=5)
        mutator.mutate(distributed_snapshot, RNG)
        assert len(distributed_snapshot.scheduler.running) == original_running + 5


class TestTransferCorruptionMutator:
    def test_corrupts_transfer_block_ids(self, distributed_snapshot: Snapshot) -> None:
        mutator = TransferCorruptionMutator()
        mutator.mutate(distributed_snapshot, RNG)
        assert distributed_snapshot.distributed is not None
        assert distributed_snapshot.distributed.pending_transfers

    def test_creates_transfer_if_none(self, snapshot: Snapshot) -> None:
        mutator = TransferCorruptionMutator()
        mutator.mutate(snapshot, RNG)
        if snapshot.distributed is not None:
            assert snapshot.distributed.pending_transfers


class TestChunkPlanMismatchMutator:
    def test_changes_total_chunks(self, distributed_snapshot: Snapshot) -> None:
        assert distributed_snapshot.distributed is not None
        original_totals = [
            t.total_chunks for t in distributed_snapshot.distributed.pending_transfers
        ]
        mutator = ChunkPlanMismatchMutator()
        mutator.mutate(distributed_snapshot, RNG)
        new_totals = [t.total_chunks for t in distributed_snapshot.distributed.pending_transfers]
        assert new_totals != original_totals or len(new_totals) != len(original_totals)

    def test_total_chunks_stays_positive(self, distributed_snapshot: Snapshot) -> None:
        mutator = ChunkPlanMismatchMutator()
        for seed in range(20):
            snap = make_snapshot(with_distributed=True)
            mutator.mutate(snap, Random(seed))
            assert snap.distributed is not None
            for t in snap.distributed.pending_transfers:
                assert t.total_chunks >= 1


class TestStagingRingLeakMutator:
    def test_adds_leaked_transfers(self, distributed_snapshot: Snapshot) -> None:
        mutator = StagingRingLeakMutator(leak_count=3)
        mutator.mutate(distributed_snapshot, RNG)
        assert distributed_snapshot.distributed is not None
        uncommitted = [
            t for t in distributed_snapshot.distributed.pending_transfers if not t.is_committed
        ]
        assert len(uncommitted) >= 3
