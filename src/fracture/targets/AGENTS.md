# Targets Module Rules

## Ownership

- The `Target` protocol and `WarmupConfig` live in `target.py`.
- All target-domain errors live in `errors.py`.
- `base.py` provides `BaseTarget`, an ABC with shared utilities (timing, serialization).
- Each engine adapter gets its own file named after the engine: `vllm.py`, `sglang.py`.

## Adding a New Engine Target

1. Create a new file named after the engine (e.g. `sglang.py`).
2. Import the engine's real types at the top of the file -- never use `Any` or `object` for library types.
3. Subclass `BaseTarget` and implement all abstract methods.
4. Call `register("engine_name", YourTarget)` at module level.
5. Type all instance attributes with their actual library types (e.g. `self._scheduler: Scheduler | None = None`).

## Library Types

When integrating an engine, import and use its concrete types:

- **vLLM:** `from vllm import LLM`, `from vllm.v1.core.sched.scheduler import Scheduler`, `from vllm.v1.core.kv_cache_manager import KVCacheManager`
- **SGLang:** `from sglang.srt.managers.scheduler import Scheduler`, `from sglang.srt.mem_cache.radix_cache import RadixCache`, `from sglang.srt.managers.schedule_batch import ScheduleBatch, Req`

## Rules

- No `Any` -- use library types for engine objects, `Metadata`/`EngineSpecificState` from `fracture.snapshot` for dict fields.
- No `hasattr`/`getattr`/`setattr` -- access attributes directly using declared types. If the type stub is missing an attribute, fix the stub in `typings/`.
- No lazy imports -- `import vllm` at the top, not inside a function.
- No imports from `fracture.types`, `fracture.interfaces`, or `fracture.errors` -- those files do not exist. Use `fracture.targets.errors` for error types.
