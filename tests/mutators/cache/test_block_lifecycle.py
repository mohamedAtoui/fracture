"""Tests for block lifecycle mutators."""

from __future__ import annotations

from random import Random

from fracture.mutators.cache.block_lifecycle import (
    CowViolationMutator,
    CrossContaminationMutator,
    DoubleAllocMutator,
    PoolExhaustionMutator,
    RefCountLeakMutator,
    RefCountUnderflowMutator,
    StaleBlockMutator,
)
from fracture.snapshot import Block, CacheState, SchedulerState, Snapshot
from tests.conftest import make_snapshot

RNG = Random(42)


class TestDoubleAllocMutator:
    def test_puts_allocated_block_in_free(self, snapshot: Snapshot) -> None:
        original_free = set(snapshot.cache.free_block_ids)
        mutator = DoubleAllocMutator()
        mutator.mutate(snapshot, RNG)
        new_free = snapshot.cache.free_block_ids - original_free
        assert new_free, "At least one allocated block should now appear in free_block_ids"

    def test_returns_same_instance(self, snapshot: Snapshot) -> None:
        mutator = DoubleAllocMutator()
        assert mutator.mutate(snapshot, RNG) is snapshot

    def test_noop_on_empty(self, empty_snapshot: Snapshot) -> None:
        mutator = DoubleAllocMutator()
        mutator.mutate(empty_snapshot, RNG)


class TestRefCountLeakMutator:
    def test_increments_ref_count(self, snapshot: Snapshot) -> None:
        original_refs = {b.id: b.ref_count for b in snapshot.cache.blocks}
        mutator = RefCountLeakMutator()
        mutator.mutate(snapshot, RNG)
        increased = any(b.ref_count > original_refs[b.id] for b in snapshot.cache.blocks)
        assert increased

    def test_respects_max_leak(self) -> None:
        snap = make_snapshot()
        mutator = RefCountLeakMutator(max_leak=1)
        original_refs = {b.id: b.ref_count for b in snap.cache.blocks}
        mutator.mutate(snap, Random(0))
        for b in snap.cache.blocks:
            assert b.ref_count - original_refs[b.id] <= 1


class TestRefCountUnderflowMutator:
    def test_sets_negative_ref_count(self, snapshot: Snapshot) -> None:
        mutator = RefCountUnderflowMutator()
        mutator.mutate(snapshot, RNG)
        has_negative = any(b.ref_count < 0 for b in snapshot.cache.blocks)
        assert has_negative


class TestPoolExhaustionMutator:
    def test_drains_free_pool(self, snapshot: Snapshot) -> None:
        mutator = PoolExhaustionMutator(keep_free=1)
        mutator.mutate(snapshot, RNG)
        assert len(snapshot.cache.free_block_ids) <= 1

    def test_noop_when_already_empty(self) -> None:
        snap = make_snapshot()
        snap.cache.free_block_ids = set()
        mutator = PoolExhaustionMutator()
        mutator.mutate(snap, RNG)
        assert len(snap.cache.free_block_ids) == 0


class TestStaleBlockMutator:
    def test_removes_request_leaves_blocks(self, snapshot: Snapshot) -> None:
        original_requests = set(snapshot.scheduler.requests.keys())
        mutator = StaleBlockMutator()
        mutator.mutate(snapshot, RNG)
        removed = original_requests - set(snapshot.scheduler.requests.keys())
        if removed:
            victim = removed.pop()
            assert victim in snapshot.cache.block_table


class TestCowViolationMutator:
    def test_modifies_shared_block(self) -> None:
        snap = make_snapshot()
        snap.cache.blocks = [
            Block(id=0, ref_count=2, content_hash=111),
            Block(id=1, ref_count=1, content_hash=222),
        ]
        snap.cache.block_table = {"r0": [0, 1]}
        snap.cache.free_block_ids = set()
        mutator = CowViolationMutator()
        mutator.mutate(snap, Random(7))
        modified = snap.cache.blocks[0]
        assert modified.content_hash != 111 or modified.last_written_by is not None

    def test_noop_no_shared_blocks(self) -> None:
        snap = Snapshot(
            cache=CacheState(
                blocks=[Block(id=0, ref_count=1)],
                block_table={"r0": [0]},
                free_block_ids=set(),
            ),
            scheduler=SchedulerState(waiting=[], running=["r0"], requests={}),
        )
        mutator = CowViolationMutator()
        result = mutator.mutate(snap, RNG)
        assert result is snap


class TestCrossContaminationMutator:
    def test_injects_foreign_block(self, snapshot: Snapshot) -> None:
        tables_before = {k: list(v) for k, v in snapshot.cache.block_table.items()}
        mutator = CrossContaminationMutator()
        mutator.mutate(snapshot, RNG)
        changed = any(tables_before[k] != snapshot.cache.block_table[k] for k in tables_before)
        assert changed

    def test_noop_single_request(self) -> None:
        snap = Snapshot(
            cache=CacheState(
                blocks=[Block(id=0)],
                block_table={"r0": [0]},
                free_block_ids=set(),
            ),
            scheduler=SchedulerState(waiting=[], running=["r0"], requests={}),
        )
        mutator = CrossContaminationMutator()
        mutator.mutate(snap, RNG)
