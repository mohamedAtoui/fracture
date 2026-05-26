"""Block lifecycle mutation strategies.

These mutators perturb the lifecycle of KV cache blocks -- ref counts,
free/allocated tracking, copy-on-write semantics, and cleanup paths.
They model the most common class of real-world bugs: memory management
defects that cause leaks, double-frees, and use-after-free.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

from fracture.snapshot import Block, Snapshot


@dataclass
class DoubleAllocMutator:
    """Put an allocated block into free_block_ids too.

    Models the double-allocation bug where a block appears in both the
    free pool and a request's block table simultaneously. Real engines
    may then allocate the "free" block to a new request, causing two
    requests to write to the same physical memory.
    """

    name: str = "double_alloc"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        allocated = snapshot.cache.allocated_block_ids
        if not allocated:
            return snapshot
        victim = rng.choice(list(allocated))
        snapshot.cache.free_block_ids.add(victim)
        return snapshot


@dataclass
class RefCountLeakMutator:
    """Increment a block's ref_count without a corresponding allocation.

    Models ref count leaks where a block's ref_count is incremented
    (e.g. during prefix sharing or CoW) but never decremented, preventing
    the block from ever being freed. The block becomes permanently pinned.
    """

    name: str = "ref_count_leak"
    max_leak: int = 5

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        if not snapshot.cache.blocks:
            return snapshot
        idx = rng.randrange(len(snapshot.cache.blocks))
        old = snapshot.cache.blocks[idx]
        leak = rng.randint(1, self.max_leak)
        snapshot.cache.blocks[idx] = Block(
            id=old.id,
            ref_count=old.ref_count + leak,
            content_hash=old.content_hash,
            tokens=old.tokens,
            allocated_step=old.allocated_step,
            last_written_by=old.last_written_by,
        )
        return snapshot


@dataclass
class RefCountUnderflowMutator:
    """Set a block's ref_count to a negative value.

    Models the underflow bug where ref_count is decremented past zero,
    typically from a double-free or missing increment during CoW. In real
    engines this causes the block to be freed while still in use.
    """

    name: str = "ref_count_underflow"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        if not snapshot.cache.blocks:
            return snapshot
        idx = rng.randrange(len(snapshot.cache.blocks))
        old = snapshot.cache.blocks[idx]
        snapshot.cache.blocks[idx] = Block(
            id=old.id,
            ref_count=-rng.randint(1, 3),
            content_hash=old.content_hash,
            tokens=old.tokens,
            allocated_step=old.allocated_step,
            last_written_by=old.last_written_by,
        )
        return snapshot


@dataclass
class PoolExhaustionMutator:
    """Move most free blocks out of the free pool.

    Models memory pressure where the free pool is nearly empty. Tests
    whether the engine handles allocation failures gracefully or crashes
    with assertion errors and null references.
    """

    name: str = "pool_exhaustion"
    keep_free: int = 1

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        free = list(snapshot.cache.free_block_ids)
        if len(free) <= self.keep_free:
            return snapshot
        to_remove = rng.sample(free, len(free) - self.keep_free)
        for bid in to_remove:
            snapshot.cache.free_block_ids.discard(bid)
        return snapshot


@dataclass
class StaleBlockMutator:
    """Remove a request from the scheduler but leave its blocks allocated.

    Models the bug where a request completes or is preempted but its blocks
    are not returned to the free pool. The blocks become permanently leaked,
    reducing available capacity until OOM.
    """

    name: str = "stale_block"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        candidates = [
            rid for rid in snapshot.scheduler.running if snapshot.cache.block_table.get(rid)
        ]
        if not candidates:
            return snapshot
        victim = rng.choice(candidates)
        snapshot.scheduler.running.remove(victim)
        del snapshot.scheduler.requests[victim]
        return snapshot


@dataclass
class CowViolationMutator:
    """Modify a shared block (ref_count > 1) without copying it.

    Models copy-on-write failures in beam search and parallel sampling.
    When multiple sequences share a block, writing to it without first
    making a private copy corrupts all sharing sequences.
    """

    name: str = "cow_violation"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        shared = [(i, b) for i, b in enumerate(snapshot.cache.blocks) if b.ref_count > 1]
        if not shared:
            return snapshot
        idx, old = rng.choice(shared)
        snapshot.cache.blocks[idx] = Block(
            id=old.id,
            ref_count=old.ref_count,
            content_hash=rng.randint(0, 2**32),
            tokens=old.tokens,
            allocated_step=old.allocated_step,
            last_written_by=f"cow_violator_{rng.randint(0, 999)}",
        )
        return snapshot


@dataclass
class CrossContaminationMutator:
    """Copy block IDs from one request's table into another.

    Models the bug where request A reads KV data that was written by
    request B, due to incorrect block table management. This causes
    silent output corruption without crashes.
    """

    name: str = "cross_contamination"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        tables = [(rid, blocks) for rid, blocks in snapshot.cache.block_table.items() if blocks]
        if len(tables) < 2:
            return snapshot
        src_rid, src_blocks = rng.choice(tables)
        dst_candidates = [(r, b) for r, b in tables if r != src_rid and b]
        if not dst_candidates:
            return snapshot
        _dst_rid, dst_blocks = rng.choice(dst_candidates)
        inject_idx = rng.randrange(len(dst_blocks))
        donor_block = rng.choice(src_blocks)
        dst_blocks[inject_idx] = donor_block
        return snapshot
