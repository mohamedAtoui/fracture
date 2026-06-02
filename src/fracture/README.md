# fracture

Core package for internal state snapshot fuzzing of LLM inference engines.

## Layout

```
fracture/
  __init__.py       # Public API and Campaign entry point
  snapshot.py       # Shared data model (Block, CacheState, Snapshot, etc.)
  loop.py           # FuzzLoop: snapshot -> mutate -> restore -> step -> check
  mutators/         # Snapshot mutation strategies (cache, scheduler, speculative, distributed)
  oracles/          # Bug detection oracles (crash, invariant, output, accounting, memory leak)
  targets/          # Engine adapters (vLLM, future: SGLang)
```

## Key Entry Points

- `fracture.Campaign(target=...).run()` -- run a fuzzing campaign with defaults
- `FuzzLoop(target, mutator, oracle, config)` -- full control over the loop
- `Snapshot` -- the engine-agnostic state model everything operates on
