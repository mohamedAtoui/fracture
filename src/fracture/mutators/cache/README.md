# fracture.mutators.cache

KV cache domain mutation strategies.

## Files

| File | Domain Function |
|---|---|
| `block_table.py` | Block-to-request mapping corruption (swaps, corrupts, truncations, aliasing) |
| `block_lifecycle.py` | Block memory management defects (double alloc, ref count, CoW, leaks) |
| `prefix_cache.py` | Prefix cache corruption (false hits, evictions, namespace collisions, phantoms) |

## Adding a Mutator

If your mutator targets KV cache blocks, the block table, or the prefix cache, add it here. See the parent `AGENTS.md` for conventions.
