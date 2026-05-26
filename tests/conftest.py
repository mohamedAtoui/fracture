"""Shared test fixtures: synthetic snapshots for testing without a GPU."""

from __future__ import annotations

import pytest

from fracture.types import (
    Block,
    CacheState,
    RequestState,
    SchedulerState,
    Snapshot,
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
) -> Snapshot:
    """Build a structurally valid synthetic snapshot.

    Allocates blocks round-robin to requests, puts the rest in free set,
    and creates prefix cache entries for allocated blocks.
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

    return Snapshot(cache=cache, scheduler=scheduler)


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
