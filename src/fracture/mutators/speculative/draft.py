"""Speculative decoding mutation strategies.

These mutators perturb the draft/verify state used by speculative decoding,
simulating the class of bugs that cause token acceptance errors, position
drift, and KV cache desync between draft and target models.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

from fracture.snapshot import Snapshot, SpeculativeState


def _ensure_speculative(snapshot: Snapshot) -> SpeculativeState:
    if snapshot.speculative is None:
        snapshot.speculative = SpeculativeState()
    return snapshot.speculative


@dataclass
class BonusTokenMismatchMutator:
    """Set bonus_token different from what the KV cache stores.

    Models the bug where the bonus token (the extra token accepted beyond
    the draft length) doesn't match the KV cache entry at that position.
    The engine then reads stale attention values on the next step.
    """

    name: str = "bonus_token_mismatch"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        spec = _ensure_speculative(snapshot)
        candidates = list(snapshot.scheduler.running)
        if not candidates:
            return snapshot
        victim = rng.choice(candidates)
        spec.bonus_tokens[victim] = rng.randint(0, 32000)
        return snapshot


@dataclass
class PositionDesyncMutator:
    """Shift position_id by +/- N after simulated draft rejection.

    Models the position ID desynchronization bug where rejecting draft
    tokens doesn't correctly rewind the position counter, causing all
    subsequent positional encodings to be off.
    """

    name: str = "position_desync"
    max_shift: int = 5

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        _ensure_speculative(snapshot)
        candidates = [
            req
            for req in snapshot.scheduler.requests.values()
            if req.request_id in snapshot.scheduler.running
        ]
        if not candidates:
            return snapshot
        victim = rng.choice(candidates)
        shift = rng.choice([-1, 1]) * rng.randint(1, self.max_shift)
        victim.position_id = max(0, victim.position_id + shift)
        return snapshot


@dataclass
class RaggedAcceptanceMutator:
    """Set different accepted_counts across requests in same batch.

    Models the ragged tensor misalignment bug in batched speculative
    decoding where different requests accept different numbers of tokens,
    but the engine processes them as if they all accepted the same count.
    """

    name: str = "ragged_acceptance"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        spec = _ensure_speculative(snapshot)
        running = list(snapshot.scheduler.running)
        if len(running) < 2:
            return snapshot
        for rid in running:
            draft_len = len(spec.draft_tokens.get(rid, []))
            if draft_len == 0:
                draft_len = rng.randint(1, 5)
                spec.draft_tokens[rid] = [rng.randint(0, 32000) for _ in range(draft_len)]
            spec.accepted_counts[rid] = rng.randint(0, draft_len)
        return snapshot


@dataclass
class DraftCacheDivergenceMutator:
    """Make draft_block_table point to different blocks than main block_table.

    Models the bug where the draft model's KV cache and the target model's
    KV cache use different block mappings for the same request. After
    verification, the target model reads the wrong KV data.
    """

    name: str = "draft_cache_divergence"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        spec = _ensure_speculative(snapshot)
        candidates = [
            (rid, blocks) for rid, blocks in snapshot.cache.block_table.items() if blocks
        ]
        if not candidates:
            return snapshot
        rid, main_blocks = rng.choice(candidates)
        all_ids = [b.id for b in snapshot.cache.blocks]
        if not all_ids:
            return snapshot
        divergent = [rng.choice(all_ids) for _ in main_blocks]
        spec.draft_block_table[rid] = divergent
        return snapshot


@dataclass
class QuantNoiseAcceptanceMutator:
    """Perturb accepted_counts to simulate lossy quantization silently
    accepting bad draft tokens.

    Models the bug where quantization noise in the target model's logits
    causes tokens to be incorrectly accepted that would be rejected at
    full precision. The accepted_count ends up higher than it should be.
    """

    name: str = "quant_noise_acceptance"
    max_extra: int = 3

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        spec = _ensure_speculative(snapshot)
        running = list(snapshot.scheduler.running)
        if not running:
            return snapshot
        victim = rng.choice(running)
        draft_len = len(spec.draft_tokens.get(victim, []))
        if draft_len == 0:
            draft_len = rng.randint(1, 5)
            spec.draft_tokens[victim] = [rng.randint(0, 32000) for _ in range(draft_len)]
        extra = rng.randint(1, self.max_extra)
        spec.accepted_counts[victim] = min(draft_len + extra, draft_len + self.max_extra)
        return snapshot
