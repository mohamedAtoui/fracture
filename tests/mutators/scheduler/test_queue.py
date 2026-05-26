"""Tests for scheduler queue mutation strategies."""

from __future__ import annotations

import copy
from random import Random

from fracture.mutators.scheduler.queue import (
    InjectTarget,
    RequestInjectMutator,
    SchedulerReorderMutator,
)
from fracture.snapshot import Snapshot
from tests.conftest import make_snapshot

RNG = Random(42)


class TestSchedulerReorderMutator:
    def test_reorders_waiting_queue(self) -> None:
        snap = make_snapshot(num_requests=8, blocks_per_request=1)
        mutator = SchedulerReorderMutator()

        if len(snap.scheduler.waiting) < 2:
            return

        reordered = False
        for seed in range(10):
            test_snap = copy.deepcopy(snap)
            original_waiting = list(test_snap.scheduler.waiting)
            mutator.mutate(test_snap, Random(seed + 1))
            if test_snap.scheduler.waiting != original_waiting:
                reordered = True
                assert set(test_snap.scheduler.waiting) == set(original_waiting)
                break

        assert reordered


class TestRequestInjectMutator:
    def test_injects_to_running(self, snapshot: Snapshot) -> None:
        original_running_len = len(snapshot.scheduler.running)
        original_requests_len = len(snapshot.scheduler.requests)
        original_request_ids = set(snapshot.scheduler.requests)

        mutator = RequestInjectMutator()
        mutator.mutate(snapshot, RNG)

        assert len(snapshot.scheduler.running) == original_running_len + 1
        assert len(snapshot.scheduler.requests) == original_requests_len + 1

        new_ids = set(snapshot.scheduler.requests) - original_request_ids
        assert len(new_ids) == 1
        phantom_id = new_ids.pop()
        assert phantom_id.startswith("phantom_")

    def test_injects_to_waiting(self, snapshot: Snapshot) -> None:
        original_waiting_len = len(snapshot.scheduler.waiting)
        mutator = RequestInjectMutator(target=InjectTarget.WAITING)
        mutator.mutate(snapshot, RNG)
        assert len(snapshot.scheduler.waiting) == original_waiting_len + 1

    def test_allocates_blocks(self, snapshot: Snapshot) -> None:
        original_request_ids = set(snapshot.scheduler.requests)
        has_free = bool(snapshot.cache.free_block_ids)

        mutator = RequestInjectMutator(allocate_blocks=True)
        mutator.mutate(snapshot, RNG)

        new_ids = set(snapshot.scheduler.requests) - original_request_ids
        phantom_id = new_ids.pop()

        if has_free:
            assert phantom_id in snapshot.cache.block_table
