"""Block table mutation strategies.

These mutators perturb the mapping from requests to KV cache blocks,
simulating the kinds of block management bugs that have caused real
corruption in vLLM and SGLang.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from random import Random

from fracture.types import Snapshot


@dataclass
class BlockSwapMutator:
    """Swap two block IDs within a request's block table.

    Models bugs where block remapping or migration swaps entries,
    causing a request to read KV data from the wrong block.
    """

    name: str = "block_swap"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        s = copy.deepcopy(snapshot)
        tables_with_blocks = [
            (req_id, blocks) for req_id, blocks in s.cache.block_table.items() if len(blocks) >= 2
        ]
        if not tables_with_blocks:
            return s

        _req_id, blocks = rng.choice(tables_with_blocks)
        i, j = rng.sample(range(len(blocks)), 2)
        blocks[i], blocks[j] = blocks[j], blocks[i]
        return s


@dataclass
class BlockCorruptMutator:
    """Replace a block ID in a request's table with a different block.

    Simulates a request reading from the wrong block entirely — either
    a free block (stale data), another request's block (cross-request
    contamination), or a nonexistent block ID (crash).
    """

    name: str = "block_corrupt"
    use_free_blocks: bool = True
    use_other_request_blocks: bool = True
    use_invalid_ids: bool = False

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        s = copy.deepcopy(snapshot)
        non_empty = [(req_id, blocks) for req_id, blocks in s.cache.block_table.items() if blocks]
        if not non_empty:
            return s

        req_id, blocks = rng.choice(non_empty)
        idx = rng.randrange(len(blocks))

        candidates: list[int] = []
        if self.use_free_blocks:
            candidates.extend(s.cache.free_block_ids)
        if self.use_other_request_blocks:
            for other_id, other_blocks in s.cache.block_table.items():
                if other_id != req_id:
                    candidates.extend(other_blocks)
        if self.use_invalid_ids:
            max_id = max((b.id for b in s.cache.blocks), default=0)
            candidates.append(max_id + 1)
            candidates.append(-1)

        current = blocks[idx]
        candidates = [c for c in candidates if c != current]

        if candidates:
            blocks[idx] = rng.choice(candidates)

        return s
