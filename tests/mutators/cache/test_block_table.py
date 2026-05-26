"""Tests for block table mutation strategies."""

from __future__ import annotations

from random import Random

from fracture.mutators.cache.block_table import (
    BlockCorruptMutator,
    BlockSwapMutator,
    CorruptionSource,
)
from fracture.snapshot import Snapshot

RNG = Random(42)


class TestBlockSwapMutator:
    def test_swaps_two_blocks(self, snapshot: Snapshot) -> None:
        original_tables = {k: list(v) for k, v in snapshot.cache.block_table.items()}
        mutator = BlockSwapMutator()
        mutator.mutate(snapshot, RNG)

        any_swapped = False
        for req_id in original_tables:
            if original_tables[req_id] != snapshot.cache.block_table[req_id]:
                orig = set(original_tables[req_id])
                mut = set(snapshot.cache.block_table[req_id])
                assert orig == mut, "Swap should only reorder, not change block IDs"
                any_swapped = True

        assert any_swapped, "At least one request's block table should be swapped"

    def test_mutates_in_place(self, snapshot: Snapshot) -> None:
        mutator = BlockSwapMutator()
        result = mutator.mutate(snapshot, RNG)
        assert result is snapshot

    def test_handles_empty_snapshot(self, empty_snapshot: Snapshot) -> None:
        mutator = BlockSwapMutator()
        result = mutator.mutate(empty_snapshot, RNG)
        assert result.cache.block_table == {}


class TestBlockCorruptMutator:
    def test_corrupts_block_id(self, snapshot: Snapshot) -> None:
        original_tables = {k: list(v) for k, v in snapshot.cache.block_table.items()}
        mutator = BlockCorruptMutator()
        mutator.mutate(snapshot, RNG)

        changed = False
        for req_id in original_tables:
            if original_tables[req_id] != snapshot.cache.block_table[req_id]:
                changed = True
                break
        assert changed

    def test_invalid_id_source(self, snapshot: Snapshot) -> None:
        mutator = BlockCorruptMutator(
            sources=frozenset({CorruptionSource.INVALID_IDS}),
        )
        all_original_ids = {b.id for b in snapshot.cache.blocks}
        mutator.mutate(snapshot, RNG)

        for blocks in snapshot.cache.block_table.values():
            for bid in blocks:
                if bid not in all_original_ids:
                    return
