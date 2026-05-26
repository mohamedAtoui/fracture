"""Block table mutation strategies.

These mutators perturb the mapping from requests to KV cache blocks,
simulating the kinds of block management bugs that have caused real
corruption in vLLM and SGLang.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from random import Random

from fracture.snapshot import Snapshot


class CorruptionSource(Enum):
    """Where to draw a replacement block ID from when corrupting a block table entry."""

    FREE_BLOCKS = auto()
    OTHER_REQUEST_BLOCKS = auto()
    INVALID_IDS = auto()


DEFAULT_CORRUPTION_SOURCES = frozenset(
    {
        CorruptionSource.FREE_BLOCKS,
        CorruptionSource.OTHER_REQUEST_BLOCKS,
    }
)


@dataclass
class BlockSwapMutator:
    """Swap two block IDs within a request's block table.

    Models bugs where block remapping or migration swaps entries,
    causing a request to read KV data from the wrong block.
    """

    name: str = "block_swap"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        tables_with_blocks = [
            (req_id, blocks)
            for req_id, blocks in snapshot.cache.block_table.items()
            if len(blocks) >= 2
        ]
        if not tables_with_blocks:
            return snapshot

        _req_id, blocks = rng.choice(tables_with_blocks)
        i, j = rng.sample(range(len(blocks)), 2)
        blocks[i], blocks[j] = blocks[j], blocks[i]
        return snapshot


@dataclass
class BlockCorruptMutator:
    """Replace a block ID in a request's table with a different block.

    Simulates a request reading from the wrong block entirely -- either
    a free block (stale data), another request's block (cross-request
    contamination), or a nonexistent block ID (crash).

    Control which pools to draw from via ``sources``::

        BlockCorruptMutator(sources={CorruptionSource.FREE_BLOCKS, CorruptionSource.INVALID_IDS})
    """

    name: str = "block_corrupt"
    sources: frozenset[CorruptionSource] = field(
        default_factory=lambda: DEFAULT_CORRUPTION_SOURCES,
    )

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        non_empty = [
            (req_id, blocks) for req_id, blocks in snapshot.cache.block_table.items() if blocks
        ]
        if not non_empty:
            return snapshot

        req_id, blocks = rng.choice(non_empty)
        idx = rng.randrange(len(blocks))

        candidates: list[int] = []
        if CorruptionSource.FREE_BLOCKS in self.sources:
            candidates.extend(snapshot.cache.free_block_ids)
        if CorruptionSource.OTHER_REQUEST_BLOCKS in self.sources:
            for other_id, other_blocks in snapshot.cache.block_table.items():
                if other_id != req_id:
                    candidates.extend(other_blocks)
        if CorruptionSource.INVALID_IDS in self.sources:
            max_id = max((b.id for b in snapshot.cache.blocks), default=0)
            candidates.append(max_id + 1)
            candidates.append(-1)

        current = blocks[idx]
        candidates = [c for c in candidates if c != current]

        if candidates:
            blocks[idx] = rng.choice(candidates)

        return snapshot


@dataclass
class BlockBoundaryCorruptMutator:
    """Corrupt the block at the exact block_size boundary in a request's table.

    Models bugs triggered at block boundaries during chunked prefill or
    append operations, where off-by-one errors cause the engine to
    reference the wrong block when crossing a boundary.
    """

    name: str = "block_boundary_corrupt"
    block_size: int = 16

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        non_empty = [
            (rid, blocks) for rid, blocks in snapshot.cache.block_table.items() if len(blocks) >= 2
        ]
        if not non_empty:
            return snapshot
        _rid, blocks = rng.choice(non_empty)
        req = snapshot.scheduler.requests.get(_rid)
        if req is None:
            return snapshot
        boundary_idx = req.prompt_len // self.block_size
        if boundary_idx >= len(blocks):
            boundary_idx = len(blocks) - 1
        all_ids = [b.id for b in snapshot.cache.blocks]
        candidates = [bid for bid in all_ids if bid != blocks[boundary_idx]]
        if candidates:
            blocks[boundary_idx] = rng.choice(candidates)
        return snapshot


@dataclass
class BlockTableTruncationMutator:
    """Remove the last N blocks from a request's block list.

    Models the bug where block table metadata is not updated after a
    preemption or partial free, leaving the request with fewer blocks
    than it needs. The engine may then read past the end of its KV
    cache allocation.
    """

    name: str = "block_table_truncation"
    max_truncate: int = 3

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        non_empty = [
            (rid, blocks) for rid, blocks in snapshot.cache.block_table.items() if len(blocks) >= 2
        ]
        if not non_empty:
            return snapshot
        rid, blocks = rng.choice(non_empty)
        n = rng.randint(1, min(self.max_truncate, len(blocks) - 1))
        snapshot.cache.block_table[rid] = blocks[:-n]
        return snapshot


@dataclass
class BlockTableAliasMutator:
    """Make two requests share the exact same block list object.

    Models the aliasing bug where a shallow copy (or no copy) causes
    two requests to reference the same list. Modifications to one
    request's block table silently corrupt the other's.
    """

    name: str = "block_table_alias"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        non_empty = [(rid, blocks) for rid, blocks in snapshot.cache.block_table.items() if blocks]
        if len(non_empty) < 2:
            return snapshot
        src_rid, src_blocks = rng.choice(non_empty)
        dst_candidates = [(r, b) for r, b in non_empty if r != src_rid]
        if not dst_candidates:
            return snapshot
        dst_rid, _ = rng.choice(dst_candidates)
        snapshot.cache.block_table[dst_rid] = src_blocks
        return snapshot
