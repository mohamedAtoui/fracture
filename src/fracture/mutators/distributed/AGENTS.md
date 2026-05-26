# Distributed Subpackage Rules

## Ownership

- `transfer.py` -- mutators that perturb distributed serving state: rank cache divergence, shared memory races, scheduler pipeline hangs, transfer corruption, chunk plan mismatches, and staging ring leaks.

## Rules

- All mutators must follow the parent `mutators/AGENTS.md` conventions.
- Re-export all public types from `__init__.py`.
