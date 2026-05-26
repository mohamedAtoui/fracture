# Scheduler Subpackage Rules

## Ownership

- `queue.py` -- mutators that perturb scheduler queues (reorder, inject, duplicate) and request metadata (status, token counts, chunk offsets, preemption counters).

## Rules

- All mutators must follow the parent `mutators/AGENTS.md` conventions.
- Re-export all public types from `__init__.py`.
