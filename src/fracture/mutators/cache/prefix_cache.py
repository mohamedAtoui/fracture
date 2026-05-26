"""Prefix cache mutation strategies.

These mutators perturb the mapping from content hashes to cached blocks,
simulating prefix cache corruption bugs like false hits, stale entries,
namespace collisions, and unbounded growth.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

from fracture.snapshot import Block, Snapshot


@dataclass
class PrefixCorruptMutator:
    """Corrupt prefix cache entries by remapping hashes to wrong blocks.

    Creates false cache hits: a request looks up a prefix hash and gets
    back a block containing different data. This models the class of bugs
    where prefix matching returns stale or unrelated KV blocks.
    """

    name: str = "prefix_corrupt"
    corruption_rate: float = 0.3

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        if not snapshot.cache.prefix_cache:
            return snapshot

        all_block_ids = [b.id for b in snapshot.cache.blocks]
        if not all_block_ids:
            return snapshot

        hashes = list(snapshot.cache.prefix_cache.keys())
        num_to_corrupt = max(1, int(len(hashes) * self.corruption_rate))
        targets = rng.sample(hashes, min(num_to_corrupt, len(hashes)))

        for h in targets:
            original = snapshot.cache.prefix_cache[h]
            candidates = [bid for bid in all_block_ids if bid != original]
            if candidates:
                snapshot.cache.prefix_cache[h] = rng.choice(candidates)

        return snapshot


@dataclass
class PrefixEvictMutator:
    """Remove entries from the prefix cache.

    Simulates aggressive or untimely eviction -- a request expects a prefix
    hit but finds the entry gone. This tests whether the engine handles
    cache misses gracefully after state that assumed a hit.
    """

    name: str = "prefix_evict"
    eviction_rate: float = 0.5

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        if not snapshot.cache.prefix_cache:
            return snapshot

        hashes = list(snapshot.cache.prefix_cache.keys())
        num_to_evict = max(1, int(len(hashes) * self.eviction_rate))
        to_evict = rng.sample(hashes, min(num_to_evict, len(hashes)))

        for h in to_evict:
            evicted_block = snapshot.cache.prefix_cache.pop(h)
            snapshot.cache.free_block_ids.add(evicted_block)

        return snapshot


@dataclass
class IntraStepReuseMutator:
    """Mark a block as allocated this step then add it to the prefix cache.

    Models the intra-step reuse bug where a block allocated in the current
    step is immediately inserted into the prefix cache and matched by another
    request in the same step, before the first write has committed.
    """

    name: str = "intra_step_reuse"
    current_step: int = 0

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        allocated = snapshot.cache.allocated_block_ids
        if not allocated:
            return snapshot
        victim_id = rng.choice(list(allocated))
        idx = next(i for i, b in enumerate(snapshot.cache.blocks) if b.id == victim_id)
        old = snapshot.cache.blocks[idx]
        snapshot.cache.blocks[idx] = Block(
            id=old.id,
            ref_count=old.ref_count,
            content_hash=old.content_hash,
            tokens=old.tokens,
            allocated_step=self.current_step,
            last_written_by=old.last_written_by,
        )
        fake_hash = rng.randint(0, 2**32)
        snapshot.cache.prefix_cache[fake_hash] = victim_id
        return snapshot


@dataclass
class PrefixNamespaceCollisionMutator:
    """Add a prefix entry keyed by adapter A pointing to adapter B's block.

    Models LoRA namespace collisions: two adapters produce the same prefix
    hash but need different KV data. After this mutation, adapter A's
    lookup returns adapter B's cached block.
    """

    name: str = "prefix_namespace_collision"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        requests_with_adapters = [
            (rid, rs)
            for rid, rs in snapshot.scheduler.requests.items()
            if rs.adapter is not None and rid in snapshot.cache.block_table
        ]
        if len(requests_with_adapters) < 2:
            all_blocks = [b.id for b in snapshot.cache.blocks]
            if len(all_blocks) < 2:
                return snapshot
            fake_hash = rng.randint(0, 2**32)
            snapshot.cache.prefix_cache[fake_hash] = rng.choice(all_blocks)
            return snapshot

        src_rid, _ = rng.choice(requests_with_adapters)
        src_blocks = snapshot.cache.block_table.get(src_rid, [])
        if not src_blocks:
            return snapshot
        fake_hash = rng.randint(0, 2**32)
        snapshot.cache.prefix_cache[fake_hash] = rng.choice(src_blocks)
        return snapshot


@dataclass
class PartialPrefixEvictMutator:
    """Evict some blocks in a prefix chain, leaving others dangling.

    Models partial chain eviction: a prefix consists of multiple chained
    blocks (hash_0 -> block_0, hash_1 -> block_1, ...). Evicting only the
    middle block leaves the chain broken -- the engine may follow block_0
    to a freed block_1 and crash or read garbage.
    """

    name: str = "partial_prefix_evict"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        entries = list(snapshot.cache.prefix_cache.items())
        if len(entries) < 2:
            return snapshot
        num_to_evict = rng.randint(1, max(1, len(entries) // 2))
        to_evict = rng.sample(entries, num_to_evict)
        for h, bid in to_evict:
            del snapshot.cache.prefix_cache[h]
            snapshot.cache.free_block_ids.add(bid)
        return snapshot


@dataclass
class PhantomPrefixMutator:
    """Add a prefix entry pointing to a freed block.

    Models the phantom prefix bug: after a block is freed, the prefix
    cache retains its entry. A subsequent lookup hits the stale entry
    and the engine reads from a block that may have been reallocated
    to a different request.
    """

    name: str = "phantom_prefix"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        free = list(snapshot.cache.free_block_ids)
        if not free:
            return snapshot
        freed_block = rng.choice(free)
        phantom_hash = rng.randint(0, 2**32)
        snapshot.cache.prefix_cache[phantom_hash] = freed_block
        return snapshot


@dataclass
class UnboundedPrefixGrowthMutator:
    """Flood the prefix cache with entries consuming all free blocks.

    Models the unbounded growth bug where the prefix cache is not capped
    and grows to consume all available blocks, leaving none for new
    allocations. The engine may then fail with OOM or an assertion error.
    """

    name: str = "unbounded_prefix_growth"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        free = list(snapshot.cache.free_block_ids)
        if not free:
            return snapshot
        for bid in free:
            fake_hash = rng.randint(0, 2**64)
            snapshot.cache.prefix_cache[fake_hash] = bid
        snapshot.cache.free_block_ids.clear()
        return snapshot
