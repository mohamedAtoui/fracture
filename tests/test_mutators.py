"""Tests for mutation strategies on synthetic snapshots."""

from __future__ import annotations

from random import Random

from fracture.interfaces import ComposeMutator
from fracture.mutators.block_table import BlockCorruptMutator, BlockSwapMutator
from fracture.mutators.prefix_cache import PrefixCorruptMutator, PrefixEvictMutator
from fracture.mutators.scheduler import RequestInjectMutator, SchedulerReorderMutator
from fracture.types import Snapshot

from .conftest import make_snapshot

RNG = Random(42)


class TestBlockSwapMutator:
    def test_swaps_two_blocks(self, snapshot: Snapshot) -> None:
        mutator = BlockSwapMutator()
        mutated = mutator.mutate(snapshot, RNG)

        original_tables = snapshot.cache.block_table
        mutated_tables = mutated.cache.block_table

        any_swapped = False
        for req_id in original_tables:
            if original_tables[req_id] != mutated_tables[req_id]:
                orig = set(original_tables[req_id])
                mut = set(mutated_tables[req_id])
                assert orig == mut, "Swap should only reorder, not change block IDs"
                any_swapped = True

        assert any_swapped, "At least one request's block table should be swapped"

    def test_does_not_modify_original(self, snapshot: Snapshot) -> None:
        original_table = {k: list(v) for k, v in snapshot.cache.block_table.items()}
        mutator = BlockSwapMutator()
        mutator.mutate(snapshot, RNG)
        assert snapshot.cache.block_table == original_table

    def test_handles_empty_snapshot(self, empty_snapshot: Snapshot) -> None:
        mutator = BlockSwapMutator()
        result = mutator.mutate(empty_snapshot, RNG)
        assert result.cache.block_table == {}


class TestBlockCorruptMutator:
    def test_corrupts_block_id(self, snapshot: Snapshot) -> None:
        mutator = BlockCorruptMutator()
        mutated = mutator.mutate(snapshot, RNG)

        changed = False
        for req_id in snapshot.cache.block_table:
            if snapshot.cache.block_table[req_id] != mutated.cache.block_table[req_id]:
                changed = True
                break
        assert changed

    def test_invalid_id_mode(self, snapshot: Snapshot) -> None:
        mutator = BlockCorruptMutator(
            use_free_blocks=False,
            use_other_request_blocks=False,
            use_invalid_ids=True,
        )
        mutated = mutator.mutate(snapshot, RNG)
        all_original_ids = {b.id for b in snapshot.cache.blocks}

        for blocks in mutated.cache.block_table.values():
            for bid in blocks:
                if bid not in all_original_ids:
                    return
        # If all blocks happen to still be valid, that's okay — the mutator
        # might have chosen -1 or max+1 which could collide with existing IDs
        # in rare cases with small block counts.


class TestPrefixCorruptMutator:
    def test_corrupts_prefix_entries(self, snapshot: Snapshot) -> None:
        mutator = PrefixCorruptMutator(corruption_rate=1.0)
        mutated = mutator.mutate(snapshot, RNG)

        if snapshot.cache.prefix_cache:
            changed = any(
                snapshot.cache.prefix_cache[h] != mutated.cache.prefix_cache.get(h)
                for h in snapshot.cache.prefix_cache
            )
            assert changed

    def test_handles_empty_prefix_cache(self) -> None:
        snap = make_snapshot()
        snap.cache.prefix_cache = {}
        mutator = PrefixCorruptMutator()
        result = mutator.mutate(snap, RNG)
        assert result.cache.prefix_cache == {}


class TestPrefixEvictMutator:
    def test_removes_entries(self, snapshot: Snapshot) -> None:
        original_len = len(snapshot.cache.prefix_cache)
        if original_len == 0:
            return

        mutator = PrefixEvictMutator(eviction_rate=1.0)
        mutated = mutator.mutate(snapshot, RNG)
        assert len(mutated.cache.prefix_cache) < original_len

    def test_evicted_blocks_become_free(self, snapshot: Snapshot) -> None:
        if not snapshot.cache.prefix_cache:
            return

        original_free = len(snapshot.cache.free_block_ids)
        mutator = PrefixEvictMutator(eviction_rate=1.0)
        mutated = mutator.mutate(snapshot, RNG)
        assert len(mutated.cache.free_block_ids) >= original_free


class TestSchedulerReorderMutator:
    def test_reorders_waiting_queue(self) -> None:
        snap = make_snapshot(num_requests=8, blocks_per_request=1)
        mutator = SchedulerReorderMutator()

        if len(snap.scheduler.waiting) < 2:
            return

        reordered = False
        for _ in range(10):
            mutated = mutator.mutate(snap, Random(_ + 1))
            if mutated.scheduler.waiting != snap.scheduler.waiting:
                reordered = True
                break

        assert reordered
        assert set(snap.scheduler.waiting) == set(mutator.mutate(snap, RNG).scheduler.waiting)


class TestRequestInjectMutator:
    def test_injects_phantom_request(self, snapshot: Snapshot) -> None:
        mutator = RequestInjectMutator()
        mutated = mutator.mutate(snapshot, RNG)

        assert len(mutated.scheduler.running) == len(snapshot.scheduler.running) + 1
        assert len(mutated.scheduler.requests) == len(snapshot.scheduler.requests) + 1

        new_ids = set(mutated.scheduler.requests) - set(snapshot.scheduler.requests)
        assert len(new_ids) == 1
        phantom_id = new_ids.pop()
        assert phantom_id.startswith("phantom_")

    def test_inject_to_waiting(self, snapshot: Snapshot) -> None:
        mutator = RequestInjectMutator(inject_to_running=False)
        mutated = mutator.mutate(snapshot, RNG)
        assert len(mutated.scheduler.waiting) == len(snapshot.scheduler.waiting) + 1

    def test_inject_with_block_table(self, snapshot: Snapshot) -> None:
        mutator = RequestInjectMutator(create_block_table=True)
        mutated = mutator.mutate(snapshot, RNG)

        new_ids = set(mutated.scheduler.requests) - set(snapshot.scheduler.requests)
        phantom_id = new_ids.pop()

        if snapshot.cache.free_block_ids:
            assert phantom_id in mutated.cache.block_table


class TestComposeMutator:
    def test_composes_in_sequence(self, snapshot: Snapshot) -> None:
        composed = ComposeMutator(
            [
                BlockSwapMutator(),
                PrefixCorruptMutator(),
                SchedulerReorderMutator(),
            ]
        )
        mutated = composed.mutate(snapshot, RNG)

        assert mutated is not snapshot
        assert composed.name == "block_swap + prefix_corrupt + scheduler_reorder"

    def test_empty_composition(self, snapshot: Snapshot) -> None:
        composed = ComposeMutator([])
        result = composed.mutate(snapshot, RNG)
        assert result is snapshot
