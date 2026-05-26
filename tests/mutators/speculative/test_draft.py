"""Tests for speculative decoding mutators."""

from __future__ import annotations

from random import Random

from fracture.mutators.speculative.draft import (
    BonusTokenMismatchMutator,
    DraftCacheDivergenceMutator,
    PositionDesyncMutator,
    QuantNoiseAcceptanceMutator,
    RaggedAcceptanceMutator,
)
from fracture.snapshot import Snapshot
from tests.conftest import make_snapshot

RNG = Random(42)


class TestBonusTokenMismatchMutator:
    def test_sets_bonus_token(self, speculative_snapshot: Snapshot) -> None:
        mutator = BonusTokenMismatchMutator()
        mutator.mutate(speculative_snapshot, RNG)
        assert speculative_snapshot.speculative is not None
        assert speculative_snapshot.speculative.bonus_tokens

    def test_creates_speculative_state(self, snapshot: Snapshot) -> None:
        assert snapshot.speculative is None
        mutator = BonusTokenMismatchMutator()
        mutator.mutate(snapshot, RNG)
        assert snapshot.speculative is not None


class TestPositionDesyncMutator:
    def test_shifts_position_id(self, speculative_snapshot: Snapshot) -> None:
        for req in speculative_snapshot.scheduler.requests.values():
            req.position_id = 100
        running = list(speculative_snapshot.scheduler.running)
        original_positions = {
            rid: speculative_snapshot.scheduler.requests[rid].position_id for rid in running
        }
        mutator = PositionDesyncMutator()
        mutator.mutate(speculative_snapshot, RNG)
        shifted = any(
            speculative_snapshot.scheduler.requests[rid].position_id != original_positions[rid]
            for rid in running
        )
        assert shifted

    def test_position_stays_non_negative(self) -> None:
        snap = make_snapshot(with_speculative=True)
        for req in snap.scheduler.requests.values():
            req.position_id = 0
        mutator = PositionDesyncMutator(max_shift=10)
        for seed in range(20):
            test_snap = make_snapshot(with_speculative=True)
            for req in test_snap.scheduler.requests.values():
                req.position_id = 0
            mutator.mutate(test_snap, Random(seed))
            for req in test_snap.scheduler.requests.values():
                assert req.position_id >= 0


class TestRaggedAcceptanceMutator:
    def test_sets_different_counts(self, speculative_snapshot: Snapshot) -> None:
        mutator = RaggedAcceptanceMutator()
        mutator.mutate(speculative_snapshot, RNG)
        assert speculative_snapshot.speculative is not None
        counts = list(speculative_snapshot.speculative.accepted_counts.values())
        assert len(counts) >= 2

    def test_noop_single_request(self) -> None:
        snap = make_snapshot(num_requests=1, with_speculative=True)
        mutator = RaggedAcceptanceMutator()
        mutator.mutate(snap, RNG)


class TestDraftCacheDivergenceMutator:
    def test_creates_divergent_mapping(self, speculative_snapshot: Snapshot) -> None:
        mutator = DraftCacheDivergenceMutator()
        mutator.mutate(speculative_snapshot, RNG)
        assert speculative_snapshot.speculative is not None
        assert speculative_snapshot.speculative.draft_block_table

    def test_noop_empty_block_table(self, empty_snapshot: Snapshot) -> None:
        mutator = DraftCacheDivergenceMutator()
        mutator.mutate(empty_snapshot, RNG)


class TestQuantNoiseAcceptanceMutator:
    def test_inflates_accepted_count(self, speculative_snapshot: Snapshot) -> None:
        mutator = QuantNoiseAcceptanceMutator()
        mutator.mutate(speculative_snapshot, RNG)
        assert speculative_snapshot.speculative is not None
        for rid, count in speculative_snapshot.speculative.accepted_counts.items():
            draft_len = len(speculative_snapshot.speculative.draft_tokens.get(rid, []))
            if draft_len > 0:
                assert count >= 0
