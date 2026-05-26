# fracture.oracles

Bug detection oracles for Fracture's fuzzing loop.

## What This Package Does

Oracles examine the state before and after an engine step to determine whether a bug has been found. They produce `Finding` objects that describe the bug, its severity, and how to reproduce it.

## Built-in Oracles

| Oracle | File | Description |
|---|---|---|
| `CrashOracle` | `crash.py` | Detects unhandled exceptions during engine steps |
| `InvariantOracle` | `invariant.py` | Checks structural properties (block accounting, ref counts, prefix integrity, scheduler consistency, CoW, duplicate queues, status/queue sync, speculative consistency) |
| `OutputDivergenceOracle` | `output.py` | Detects when mutation changes model output tokens |
| `AccountingOracle` | `accounting.py` | Detects cached token, position ID, and generated length accounting drift |
| `MemoryLeakOracle` | `memory_leak.py` | Detects blocks that vanish from all pools over time |
| `DistributedConsistencyOracle` | `distributed.py` | Detects cross-rank divergence, transfer corruption, and chunk plan mismatches |

## Composition

Use `CompositeOracle` to check multiple oracles:

```python
from fracture.oracles import CompositeOracle, CrashOracle, InvariantOracle

oracle = CompositeOracle([CrashOracle(), InvariantOracle()])
```

## Adding a New Oracle

See `AGENTS.md` in this directory for conventions.
