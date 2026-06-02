"""Engine-agnostic snapshot state model.

This is the one shared module in Fracture. It defines the pure data types
that represent an inference engine's internal state. Every other module
(mutators, oracles, targets, loop) reads and writes these types.

This module has zero logic imports -- it only depends on the stdlib.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

MetadataValue = str | int | float | bool | None
Metadata = dict[str, MetadataValue]

EngineSpecificValue = str | int | float | bool | list[int] | list[list[int]] | None
EngineSpecificState = dict[str, EngineSpecificValue]


@dataclass(frozen=True)
class Block:
    """A single KV cache block in the abstract state model.

    Maps to a paged-attention block in vLLM or a node's page in SGLang's
    RadixCache. Frozen so it can be hashed and used in sets.
    """

    id: int
    ref_count: int = 0
    content_hash: int | None = None
    tokens: tuple[int, ...] | None = None
    allocated_step: int | None = None
    last_written_by: RequestId | None = None


RequestId = str
BlockId = int
ContentHash = int
BlockTable = dict[RequestId, list[BlockId]]
PrefixCache = dict[ContentHash, BlockId]


@dataclass
class RequestState:
    """Per-request metadata tracked by the scheduler."""

    request_id: RequestId
    prompt_len: int = 0
    generated_len: int = 0
    status: str = "waiting"
    adapter: str | None = None
    num_cached_tokens: int = 0
    num_preemptions: int = 0
    chunk_offset: int = 0
    position_id: int = 0
    metadata: Metadata = field(default_factory=dict)


@dataclass
class CacheState:
    """Abstract representation of KV cache state.

    Captures what every inference engine has: blocks, a mapping from requests
    to their allocated blocks, a set of free blocks, and a prefix cache.
    """

    blocks: list[Block]
    block_table: BlockTable
    free_block_ids: set[BlockId]
    prefix_cache: PrefixCache = field(default_factory=dict)

    @property
    def allocated_block_ids(self) -> set[BlockId]:
        ids: set[BlockId] = set()
        for block_ids in self.block_table.values():
            ids.update(block_ids)
        return ids

    @property
    def total_blocks(self) -> int:
        return len(self.blocks)


@dataclass
class SchedulerState:
    """Abstract representation of scheduler state."""

    waiting: list[RequestId]
    running: list[RequestId]
    requests: dict[RequestId, RequestState]


@dataclass
class TransferChunk:
    """A chunk of KV data being transferred between prefill and decode nodes."""

    request_id: RequestId
    chunk_index: int
    total_chunks: int
    block_ids: list[BlockId]
    is_committed: bool = False


@dataclass
class SpeculativeState:
    """State for speculative (draft + verify) decoding.

    Tracks draft tokens proposed per request, how many were accepted,
    bonus tokens, and the draft model's separate block table.
    """

    draft_tokens: dict[RequestId, list[int]] = field(default_factory=dict)
    accepted_counts: dict[RequestId, int] = field(default_factory=dict)
    bonus_tokens: dict[RequestId, int | None] = field(default_factory=dict)
    draft_block_table: BlockTable = field(default_factory=dict)

    @classmethod
    def ensure(cls, snapshot: Snapshot) -> SpeculativeState:
        """Return the snapshot's speculative state, creating a default if absent."""
        if snapshot.speculative is None:
            snapshot.speculative = cls()
        return snapshot.speculative


@dataclass
class DistributedState:
    """State for multi-GPU tensor-parallel and disaggregated serving.

    Tracks per-rank cache divergence and pending KV transfers between
    prefill and decode nodes.
    """

    num_ranks: int = 1
    rank_cache_divergence: dict[int, set[BlockId]] = field(default_factory=dict)
    pending_transfers: list[TransferChunk] = field(default_factory=list)

    @classmethod
    def ensure(cls, snapshot: Snapshot, num_ranks: int = 2) -> DistributedState:
        """Return the snapshot's distributed state, creating a default if absent."""
        if snapshot.distributed is None:
            snapshot.distributed = cls(num_ranks=num_ranks)
        return snapshot.distributed


@dataclass
class Snapshot:
    """A complete snapshot of an inference engine's internal state.

    This is the fundamental unit that Fracture captures, mutates, restores,
    and compares. The ``engine_specific`` dict is an escape hatch for state
    that doesn't fit the abstract model (e.g. SGLang's radix tree structure).
    """

    cache: CacheState
    scheduler: SchedulerState
    speculative: SpeculativeState | None = None
    distributed: DistributedState | None = None
    engine_specific: EngineSpecificState = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def validate(self) -> list[str]:
        """Return a list of structural issues with this snapshot.

        An empty list means the snapshot is internally consistent.
        """
        issues: list[str] = []
        block_ids = {b.id for b in self.cache.blocks}

        for req_id, block_list in self.cache.block_table.items():
            for bid in block_list:
                if bid not in block_ids:
                    issues.append(
                        f"Block {bid} in request '{req_id}' block table "
                        f"is not present in cache_state.blocks"
                    )

        for bid in self.cache.free_block_ids:
            if bid not in block_ids:
                issues.append(f"Free block {bid} is not present in cache_state.blocks")

        overlap = self.cache.free_block_ids & self.cache.allocated_block_ids
        if overlap:
            issues.append(
                f"Blocks {overlap} appear in both free_block_ids and allocated block tables"
            )

        for content_hash, bid in self.cache.prefix_cache.items():
            if bid not in block_ids:
                issues.append(
                    f"Prefix cache entry hash={content_hash} points to "
                    f"block {bid} which is not in cache_state.blocks"
                )

        all_req_ids = set(self.scheduler.waiting) | set(self.scheduler.running)
        for req_id in all_req_ids:
            if req_id not in self.scheduler.requests:
                issues.append(
                    f"Request '{req_id}' is in scheduler queues but has no RequestState entry"
                )

        if self.speculative is not None:
            for req_id, blocks in self.speculative.draft_block_table.items():
                for bid in blocks:
                    if bid not in block_ids:
                        issues.append(
                            f"Draft block {bid} for request '{req_id}' "
                            f"is not present in cache_state.blocks"
                        )

        return issues
