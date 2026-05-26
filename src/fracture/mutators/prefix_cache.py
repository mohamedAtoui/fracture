"""Prefix cache mutation strategies.

These mutators perturb the mapping from content hashes to cached blocks,
simulating prefix cache corruption bugs like false hits and stale entries.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from random import Random

from fracture.types import Snapshot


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
        s = copy.deepcopy(snapshot)
        if not s.cache.prefix_cache:
            return s

        all_block_ids = [b.id for b in s.cache.blocks]
        if not all_block_ids:
            return s

        hashes = list(s.cache.prefix_cache.keys())
        num_to_corrupt = max(1, int(len(hashes) * self.corruption_rate))
        targets = rng.sample(hashes, min(num_to_corrupt, len(hashes)))

        for h in targets:
            original = s.cache.prefix_cache[h]
            candidates = [bid for bid in all_block_ids if bid != original]
            if candidates:
                s.cache.prefix_cache[h] = rng.choice(candidates)

        return s


@dataclass
class PrefixEvictMutator:
    """Remove entries from the prefix cache.

    Simulates aggressive or untimely eviction — a request expects a prefix
    hit but finds the entry gone. This tests whether the engine handles
    cache misses gracefully after state that assumed a hit.
    """

    name: str = "prefix_evict"
    eviction_rate: float = 0.5

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        s = copy.deepcopy(snapshot)
        if not s.cache.prefix_cache:
            return s

        hashes = list(s.cache.prefix_cache.keys())
        num_to_evict = max(1, int(len(hashes) * self.eviction_rate))
        to_evict = rng.sample(hashes, min(num_to_evict, len(hashes)))

        for h in to_evict:
            evicted_block = s.cache.prefix_cache.pop(h)
            s.cache.free_block_ids.add(evicted_block)

        return s
