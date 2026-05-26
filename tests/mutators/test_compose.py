"""Tests for mutator composition (ComposeMutator)."""

from __future__ import annotations

from random import Random

from fracture.mutators.cache.block_table import BlockSwapMutator
from fracture.mutators.cache.prefix_cache import PrefixCorruptMutator
from fracture.mutators.mutator import ComposeMutator
from fracture.mutators.scheduler.queue import SchedulerReorderMutator
from fracture.snapshot import Snapshot

RNG = Random(42)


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

        assert mutated is snapshot
        assert composed.name == "block_swap + prefix_corrupt + scheduler_reorder"

    def test_empty_composition(self, snapshot: Snapshot) -> None:
        composed = ComposeMutator([])
        result = composed.mutate(snapshot, RNG)
        assert result is snapshot
