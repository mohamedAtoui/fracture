# fracture.targets

Inference engine target adapters for Fracture.

## What This Package Does

Targets translate between a specific inference engine's internal types and Fracture's abstract `Snapshot` model. The core library, mutators, and oracles all work with the abstract model -- adding a new engine means adding a new target.

## Built-in Targets

| Target | File | Engine |
|---|---|---|
| `VLLMTarget` | `vllm.py` | vLLM v1 (KVCacheManager + Scheduler) |

## Target Registry

Targets register themselves by name for discovery:

```python
from fracture.targets import TargetRegistry

target_cls = TargetRegistry.get("vllm")
print(TargetRegistry.list_names())  # ["vllm"]
```

## Adding a New Engine

See `AGENTS.md` in this directory for conventions and required library type imports.
