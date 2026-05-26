# Cache Subpackage Rules

## Ownership

- `block_table.py` -- mutators that perturb the block-to-request mapping.
- `block_lifecycle.py` -- mutators that perturb block ref counts, allocation state, and CoW semantics.
- `prefix_cache.py` -- mutators that perturb the hash-to-block prefix cache.

## Rules

- All mutators must follow the parent `mutators/AGENTS.md` conventions.
- Re-export all public types from `__init__.py`.
