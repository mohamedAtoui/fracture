"""Shared test fixtures: synthetic snapshots for testing without a GPU."""

from __future__ import annotations

import pytest

from fracture.snapshot import (
    Block,
    CacheState,
    DistributedState,
    RequestState,
    SchedulerState,
    Snapshot,
    SpeculativeState,
    TransferChunk,
)


def make_blocks(n: int = 16) -> list[Block]:
    """Create n blocks with sequential IDs."""
    return [
        Block(id=i, ref_count=1 if i < n // 2 else 0, content_hash=hash(f"block_{i}"))
        for i in range(n)
    ]


def make_snapshot(
    num_blocks: int = 16,
    num_requests: int = 3,
    blocks_per_request: int = 2,
    *,
    with_speculative: bool = False,
    with_distributed: bool = False,
) -> Snapshot:
    """Build a structurally valid synthetic snapshot.

    Allocates blocks round-robin to requests, puts the rest in free set,
    and creates prefix cache entries for allocated blocks. Optionally
    includes speculative decoding and distributed serving state.
    """
    blocks = make_blocks(num_blocks)
    block_table: dict[str, list[int]] = {}
    allocated: set[int] = set()
    requests: dict[str, RequestState] = {}
    waiting: list[str] = []
    running: list[str] = []

    for req_idx in range(num_requests):
        req_id = f"req_{req_idx}"
        start = req_idx * blocks_per_request
        req_blocks = [blocks[i % num_blocks].id for i in range(start, start + blocks_per_request)]
        block_table[req_id] = req_blocks
        allocated.update(req_blocks)

        status = "running" if req_idx < num_requests // 2 + 1 else "waiting"
        requests[req_id] = RequestState(
            request_id=req_id,
            prompt_len=128,
            generated_len=10 * req_idx,
            status=status,
        )
        if status == "running":
            running.append(req_id)
        else:
            waiting.append(req_id)

    free_ids = {b.id for b in blocks} - allocated

    prefix_cache: dict[int, int] = {}
    for b in blocks:
        if b.content_hash is not None and b.id in allocated:
            prefix_cache[b.content_hash] = b.id

    cache = CacheState(
        blocks=blocks,
        block_table=block_table,
        free_block_ids=free_ids,
        prefix_cache=prefix_cache,
    )

    scheduler = SchedulerState(
        waiting=waiting,
        running=running,
        requests=requests,
    )

    speculative: SpeculativeState | None = None
    if with_speculative:
        speculative = SpeculativeState(
            draft_tokens={rid: [100, 200, 300] for rid in running},
            accepted_counts={rid: 2 for rid in running},
            bonus_tokens={rid: 400 for rid in running},
            draft_block_table={rid: list(block_table[rid]) for rid in running},
        )

    distributed: DistributedState | None = None
    if with_distributed:
        distributed = DistributedState(
            num_ranks=2,
            rank_cache_divergence={},
            pending_transfers=[
                TransferChunk(
                    request_id=running[0] if running else "req_0",
                    chunk_index=0,
                    total_chunks=2,
                    block_ids=block_table.get(running[0] if running else "req_0", [])[:1],
                    is_committed=False,
                )
            ],
        )

    return Snapshot(
        cache=cache,
        scheduler=scheduler,
        speculative=speculative,
        distributed=distributed,
    )


@pytest.fixture
def snapshot() -> Snapshot:
    """A valid synthetic snapshot with 16 blocks and 3 requests."""
    return make_snapshot()


@pytest.fixture
def empty_snapshot() -> Snapshot:
    """An empty snapshot with no blocks or requests."""
    return Snapshot(
        cache=CacheState(blocks=[], block_table={}, free_block_ids=set()),
        scheduler=SchedulerState(waiting=[], running=[], requests={}),
    )


@pytest.fixture
def speculative_snapshot() -> Snapshot:
    """A snapshot with speculative decoding state."""
    return make_snapshot(with_speculative=True)


@pytest.fixture
def distributed_snapshot() -> Snapshot:
    """A snapshot with distributed serving state."""
    return make_snapshot(with_distributed=True)
