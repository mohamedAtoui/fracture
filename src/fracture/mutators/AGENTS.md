# Mutators Module Rules

## Ownership

- The `Mutator` protocol and `ComposeMutator` live in `mutator.py`. All mutators implement this protocol.
- Mutators are grouped by domain into subpackages:
  - `cache/` -- block table, block lifecycle, and prefix cache strategies (`block_table.py`, `block_lifecycle.py`, `prefix_cache.py`)
  - `scheduler/` -- scheduler queue and request metadata strategies (`queue.py`)
  - `speculative/` -- speculative decoding draft/verify strategies (`draft.py`)
  - `distributed/` -- cross-rank transfer and ring state strategies (`transfer.py`)

## Adding a New Mutator

1. Find the subpackage matching the domain (e.g. `cache/` for KV cache bugs). Create a new subpackage if the domain doesn't fit.
2. Create a new file or add to an existing file named after the domain function being mutated.
3. Import `Snapshot` from `fracture.snapshot` and any snapshot types you need.
4. Implement a `@dataclass` with a `name: str` field and a `mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot` method.
5. Mutate the snapshot in place and return it. The caller owns copying -- mutators never `deepcopy`.
6. Re-export from the subpackage `__init__.py` and from the top-level `mutators/__init__.py`.

## Rules

- No `Any` -- use concrete types from `fracture.snapshot`.
- No imports from `fracture.types`, `fracture.interfaces`, or `fracture.errors` -- those files do not exist.
- Mutators must be deterministic given the same `rng` seed.
