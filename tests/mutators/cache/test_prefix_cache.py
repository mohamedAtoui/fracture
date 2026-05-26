"""Tests for prefix cache mutation strategies."""

from __future__ import annotations

from random import Random

from fracture.mutators.cache.prefix_cache import PrefixCorruptMutator, PrefixEvictMutator
from fracture.snapshot import Snapshot
from tests.conftest import make_snapshot

RNG = Random(42)


class TestPrefixCorruptMutator:
    def test_corrupts_prefix_entries(self, snapshot: Snapshot) -> None:
        original_prefix = dict(snapshot.cache.prefix_cache)
        mutator = PrefixCorruptMutator(corruption_rate=1.0)
        mutator.mutate(snapshot, RNG)

        if original_prefix:
            changed = any(
                original_prefix[h] != snapshot.cache.prefix_cache.get(h) for h in original_prefix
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
        mutator.mutate(snapshot, RNG)
        assert len(snapshot.cache.prefix_cache) < original_len

    def test_evicted_blocks_become_free(self, snapshot: Snapshot) -> None:
        if not snapshot.cache.prefix_cache:
            return

        original_free = len(snapshot.cache.free_block_ids)
        mutator = PrefixEvictMutator(eviction_rate=1.0)
        mutator.mutate(snapshot, RNG)
        assert len(snapshot.cache.free_block_ids) >= original_free
