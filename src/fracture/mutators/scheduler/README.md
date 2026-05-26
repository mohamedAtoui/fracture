# fracture.mutators.scheduler

Scheduler domain mutation strategies.

## Files

| File | Domain Function |
|---|---|
| `queue.py` | Queue manipulation, request injection, status drift, capacity overflow |

## Adding a Mutator

If your mutator targets the scheduler's waiting/running queues or request metadata, add it here. See the parent `AGENTS.md` for conventions.
