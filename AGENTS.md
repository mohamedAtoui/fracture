# Fracture Project Rules

## Architecture

- **No centralized god-files.** Never create shared `types.py`, `interfaces.py`, or `errors.py` files at the package root. Each module owns its own types, protocols, and errors. If circular dependencies appear, that signals a design flaw -- fix the architecture, don't add `TYPE_CHECKING` hacks.
- **`snapshot.py` is the one shared module.** It defines pure data types (`Block`, `CacheState`, `SchedulerState`, `RequestState`, `Snapshot`) with zero logic imports. Every other module reads/writes these types.

## File Naming

- **Name files by domain function**, not by technical role. Use `mutators/mutator.py` (not `mutators/_protocol.py`), `oracles/oracle.py` (not `oracles/_types.py`), `targets/target.py` (not `targets/_base_protocol.py`).
- **No leading underscores** on module files unless they are truly private implementation details that no other module imports.

## Typing

- **`Any` is banned.** Never use `typing.Any`. Define proper type aliases (`Metadata`, `EngineSpecificState`, `EngineKwargValue`, etc.) or use union types.
- **`hasattr`/`getattr`/`setattr` are banned.** Access attributes directly using their declared types. If the type doesn't declare an attribute, fix the type or protocol — don't use runtime introspection.
- **`type: ignore` is banned.** Use `isinstance` assertions to narrow types instead. If a library returns an abstract type and you need a concrete subclass, assert the isinstance at runtime.
- **Use `dict[K, V]`** lowercase, not `Dict[K, V]` from `typing`.
- **Use library types directly.** When integrating an external library, import and use its real types. Never type a library object as `Any` or `object`.
  - vLLM: `from vllm import LLM`, `from vllm.v1.core.sched.scheduler import Scheduler`, `from vllm.v1.core.kv_cache_manager import KVCacheManager`, `from vllm.v1.core.block_pool import BlockPool, BlockHashToBlockMap`, `from vllm.v1.core.kv_cache_utils import KVCacheBlock, BlockHashWithGroupId`, `from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator`, `from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager`, `from vllm.v1.engine.core import EngineCore`, `from vllm.v1.engine.core_client import InprocClient`, `from vllm.v1.request import Request`
  - SGLang: `from sglang.srt.managers.scheduler import Scheduler`, `from sglang.srt.mem_cache.radix_cache import RadixCache`, `from sglang.srt.managers.schedule_batch import ScheduleBatch, Req`

## Style

- **Prefer list comprehensions** over `for` loops with `.append()` when building a list. Use generator expressions for `sum()`, `any()`, `all()`.
- **No free functions.** All logic must live in classes, dataclasses, or other structured types. No module-level helper functions. If a helper feels necessary, it belongs as a method on the relevant class or as a `@staticmethod`.

## Imports

- **No lazy imports.** Never use `try: import` / `except ImportError` patterns. If a package is a dependency, import it at the top of the file.
- **No `TYPE_CHECKING` guards** for imports that are used at runtime. Every import is a real import.

## Dependencies & Tooling

- **Package manager:** `uv`
- **Type checker:** `ty`
- **Linter/formatter:** `ruff`
- **Test runner:** `pytest`

## Module Ownership

- `fracture/snapshot.py` -- snapshot state model (Block, CacheState, SchedulerState, RequestState, Snapshot, SpeculativeState, DistributedState, TransferChunk)
- `fracture/mutators/mutator.py` -- Mutator protocol, ComposeMutator
- `fracture/mutators/cache/block_table.py` -- block table mutation strategies
- `fracture/mutators/cache/block_lifecycle.py` -- block lifecycle (ref count, alloc/free, CoW) mutation strategies
- `fracture/mutators/cache/prefix_cache.py` -- prefix cache mutation strategies
- `fracture/mutators/scheduler/queue.py` -- scheduler queue and request metadata mutation strategies
- `fracture/mutators/speculative/draft.py` -- speculative decoding mutation strategies
- `fracture/mutators/distributed/transfer.py` -- distributed/disaggregated serving mutation strategies
- `fracture/oracles/oracle.py` -- Oracle protocol, CompositeOracle, Finding, Violation, StepResult, Severity, FindingKind
- `fracture/oracles/invariant.py` -- structural invariant checks
- `fracture/oracles/accounting.py` -- token count, position ID, cached token accounting checks
- `fracture/oracles/memory_leak.py` -- block leak detection across steps
- `fracture/oracles/scheduling.py` -- scheduling decision divergence detection
- `fracture/oracles/distributed.py` -- cross-rank and transfer consistency checks
- `fracture/targets/target.py` -- Target protocol, WarmupConfig
- `fracture/targets/errors.py` -- all target-domain errors (FractureError, TargetNotInstalledError, etc.)
- `fracture/loop.py` -- FuzzLoop, FuzzConfig, CampaignStats
