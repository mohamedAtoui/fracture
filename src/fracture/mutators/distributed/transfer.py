"""Distributed and disaggregated serving mutation strategies.

These mutators perturb multi-GPU tensor-parallel and disaggregated
prefill/decode state, simulating bugs in cross-rank communication,
shared memory coordination, and KV transfer pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

from fracture.snapshot import (
    DistributedState,
    RequestState,
    Snapshot,
    TransferChunk,
)


def _ensure_distributed(snapshot: Snapshot) -> DistributedState:
    if snapshot.distributed is None:
        snapshot.distributed = DistributedState(num_ranks=2)
    return snapshot.distributed


@dataclass
class RankCacheDivergenceMutator:
    """Add blocks to rank_cache_divergence so ranks have different prefix states.

    Models the TP rank cache divergence bug where different GPU ranks end
    up with different prefix cache contents due to a race in the cache
    insertion path. Subsequent collective operations then hang or produce
    wrong results because ranks disagree on which blocks are cached.
    """

    name: str = "rank_cache_divergence"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        dist = _ensure_distributed(snapshot)
        all_block_ids = [b.id for b in snapshot.cache.blocks]
        if not all_block_ids:
            return snapshot
        rank = rng.randrange(dist.num_ranks)
        num_divergent = rng.randint(1, min(5, len(all_block_ids)))
        divergent = set(rng.sample(all_block_ids, num_divergent))
        if rank not in dist.rank_cache_divergence:
            dist.rank_cache_divergence[rank] = set()
        dist.rank_cache_divergence[rank] |= divergent
        return snapshot


@dataclass
class SharedMemoryRaceMutator:
    """Mark a transfer chunk as committed before all ranks have read it.

    Models the shared memory race where the sender marks a transfer as
    complete while a reader is still consuming the data. The reader
    then sees partially-overwritten memory from the next transfer.
    """

    name: str = "shared_memory_race"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        dist = _ensure_distributed(snapshot)
        running = list(snapshot.scheduler.running)
        if not running:
            return snapshot
        rid = rng.choice(running)
        blocks = snapshot.cache.block_table.get(rid, [])
        if not blocks:
            return snapshot
        chunk = TransferChunk(
            request_id=rid,
            chunk_index=0,
            total_chunks=rng.randint(2, 5),
            block_ids=blocks[: min(3, len(blocks))],
            is_committed=True,
        )
        dist.pending_transfers.append(chunk)
        return snapshot


@dataclass
class SchedulerHangMutator:
    """Fill running queue to capacity with a chunked request to simulate hang.

    Models the pipeline-parallel hang where an inverted scheduling
    condition fills the running batch completely during chunked prefill,
    leaving no room for the decode phase and deadlocking the pipeline.
    """

    name: str = "scheduler_hang"
    fill_count: int = 10

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        _ensure_distributed(snapshot)
        for i in range(self.fill_count):
            filler_id = f"hang_filler_{rng.randint(0, 99999):05d}_{i}"
            snapshot.scheduler.requests[filler_id] = RequestState(
                request_id=filler_id,
                prompt_len=rng.choice([256, 512, 1024]),
                generated_len=0,
                status="running",
                chunk_offset=rng.randint(0, 128),
            )
            snapshot.scheduler.running.append(filler_id)
        return snapshot


@dataclass
class TransferCorruptionMutator:
    """Modify block IDs in pending_transfers to mismatch receiver expectations.

    Models the KV transfer corruption bug in disaggregated serving where
    the block IDs in a transfer message don't match the blocks the
    receiver has allocated, causing it to write KV data to wrong locations.
    """

    name: str = "transfer_corruption"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        dist = _ensure_distributed(snapshot)
        if not dist.pending_transfers:
            running = list(snapshot.scheduler.running)
            if not running:
                return snapshot
            rid = rng.choice(running)
            blocks = snapshot.cache.block_table.get(rid, [])
            if not blocks:
                return snapshot
            dist.pending_transfers.append(
                TransferChunk(
                    request_id=rid,
                    chunk_index=0,
                    total_chunks=1,
                    block_ids=list(blocks),
                    is_committed=False,
                )
            )

        victim = rng.choice(dist.pending_transfers)
        if not victim.block_ids:
            return snapshot
        all_ids = [b.id for b in snapshot.cache.blocks]
        if not all_ids:
            return snapshot
        idx = rng.randrange(len(victim.block_ids))
        victim.block_ids[idx] = rng.choice(all_ids)
        return snapshot


@dataclass
class ChunkPlanMismatchMutator:
    """Change total_chunks in a pending transfer mid-flight.

    Models the chunk plan mismatch bug where the sender and receiver
    disagree on how many chunks a transfer should have, causing the
    receiver to either wait forever for a chunk that won't come or
    to miss chunks that were sent.
    """

    name: str = "chunk_plan_mismatch"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        dist = _ensure_distributed(snapshot)
        if not dist.pending_transfers:
            running = list(snapshot.scheduler.running)
            if not running:
                return snapshot
            rid = rng.choice(running)
            blocks = snapshot.cache.block_table.get(rid, [])
            dist.pending_transfers.append(
                TransferChunk(
                    request_id=rid,
                    chunk_index=0,
                    total_chunks=3,
                    block_ids=list(blocks[:2]) if blocks else [],
                    is_committed=False,
                )
            )

        victim = rng.choice(dist.pending_transfers)
        old_total = victim.total_chunks
        new_total = old_total + rng.choice([-1, 1, 2])
        victim.total_chunks = max(1, new_total)
        return snapshot


@dataclass
class StagingRingLeakMutator:
    """Mark transfer chunks as not committed after they've been processed.

    Models the staging ring leak where completed transfers are not
    properly cleaned up from the ring buffer, eventually filling it
    and blocking new transfers from being initiated.
    """

    name: str = "staging_ring_leak"
    leak_count: int = 5

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        dist = _ensure_distributed(snapshot)
        running = list(snapshot.scheduler.running)
        if not running:
            return snapshot
        for i in range(self.leak_count):
            rid = rng.choice(running)
            blocks = snapshot.cache.block_table.get(rid, [])
            dist.pending_transfers.append(
                TransferChunk(
                    request_id=rid,
                    chunk_index=i,
                    total_chunks=self.leak_count,
                    block_ids=list(blocks[:2]) if blocks else [],
                    is_committed=False,
                )
            )
        return snapshot
