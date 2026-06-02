# Fracture: Architecture & Design

## Overview

Fracture is an internal-state snapshot fuzzer for LLM inference engines. It finds deep bugs by directly manipulating the data structures that inference engines maintain — KV cache block tables, prefix cache hash maps, scheduler queues, and memory allocators — rather than sending API requests from the outside.

This document describes the architecture, extensibility model, known bug classes, and how Fracture compares to related work.

## Core Design Principle

**Fracture knows nothing about any specific engine.** All engine-specific logic lives in target adapters. The core library defines protocols (interfaces) that any engine adapter must implement.

This means:

- Adding a new engine = adding one module to `targets/`
- All existing mutators, oracles, and the fuzzing loop work immediately with any new engine
- Engine-specific invariants are checked by the target, not by the core

## Architecture

```
fracture/
  core (engine-agnostic)           targets (engine-specific)
  ├── types.py                     ├── base.py  (BaseTarget ABC)
  │   Snapshot, CacheState,        ├── vllm.py  (VLLMTarget)
  │   SchedulerState, Block,       ├── sglang.py (future)
  │   Finding, StepResult          └── flashinfer.py (future)
  ├── interfaces.py
  │   Target, Mutator, Oracle
  │   (Protocol classes)
  ├── loop.py
  │   FuzzLoop, FuzzConfig
  ├── errors.py
  │   Actionable error types
  ├── mutators/
  │   ├── block_table.py
  │   ├── prefix_cache.py
  │   └── scheduler.py
  └── oracles/
      ├── crash.py
      ├── invariant.py
      └── output.py
```

## The Three Protocols

Every extensible piece of Fracture implements one of three protocols. This is the entire contract surface.

### 1. Target — how to talk to an inference engine

```python
class Target(Protocol):
    def warmup(self, config: WarmupConfig) -> None: ...
    def snapshot(self) -> Snapshot: ...
    def restore(self, snapshot: Snapshot) -> None: ...
    def step(self) -> StepResult: ...
    def check_invariants(self) -> list[Violation]: ...
```

A Target translates between the engine's concrete internal types and Fracture's abstract `Snapshot` model. The lifecycle is:

1. **warmup** — Process real requests to build realistic internal state
2. **snapshot** — Capture current state as an abstract `Snapshot`
3. **restore** — Restore to a previously captured (or mutated) state
4. **step** — Execute one scheduler step and return the result
5. **check_invariants** — Check engine-specific structural health

### 2. Mutator — how to perturb a snapshot

```python
class Mutator(Protocol):
    name: str
    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot: ...
```

A Mutator takes a snapshot and returns a new, perturbed snapshot. Mutators must not modify the input snapshot in-place. The `rng` parameter ensures reproducibility.

### 3. Oracle — how to detect bugs

```python
class Oracle(Protocol):
    name: str
    def check(self, before: Snapshot, after: StepResult) -> Finding | None: ...
```

An Oracle examines the state before and after a step and decides whether a bug has been found. Returns `None` if clean.

## Engine-Agnostic State Model

The `Snapshot` type captures what every inference engine has in common:

```python
@dataclass(frozen=True)
class Block:
    id: int
    ref_count: int
    content_hash: int | None
    tokens: tuple[int, ...] | None

@dataclass
class CacheState:
    blocks: list[Block]
    block_table: dict[str, list[int]]     # request_id -> block_ids
    free_block_ids: set[int]
    prefix_cache: dict[int, int]          # content_hash -> block_id

@dataclass
class SchedulerState:
    waiting: list[str]                    # request_ids in queue order
    running: list[str]                    # request_ids in current batch
    requests: dict[str, RequestState]

@dataclass
class Snapshot:
    cache: CacheState
    scheduler: SchedulerState
    engine_specific: dict[str, Any]       # escape hatch for engine quirks
    timestamp: float
```

Each target adapter translates between this abstract model and the engine's concrete types. For example, `VLLMTarget.snapshot()` reads vLLM's `KVCacheManager.req_to_blocks` dict and maps it to `CacheState.block_table`.

The `engine_specific` dict is an escape hatch for state that doesn't fit the abstract model — for instance, SGLang's radix tree structure or FlashInfer's kernel configuration.

## Composability

Mutators and oracles compose naturally:

```python
# Compose mutators: apply all in sequence
mutator = ComposeMutator([
    BlockSwapMutator(),
    PrefixCorruptMutator(corruption_rate=0.1),
    SchedulerReorderMutator(),
])

# List oracles: each one is checked independently per iteration
oracles = [
    CrashOracle(),
    InvariantOracle(),
    OutputDivergenceOracle(),
]

# One-line fuzzing
campaign = fracture.Campaign(target=target, mutator=mutator, oracles=oracles, iterations=1000)
findings = campaign.run()
```

`ComposeMutator` applies mutators in sequence — each one receives the output of the previous.
Each oracle is checked independently per iteration, so a single iteration can produce
findings of different kinds (e.g. INVARIANT_VIOLATION *and* MEMORY_LEAK).

## The Fuzzing Loop

The core loop in `loop.py` implements:

```
for each iteration:
    1. Deep-copy the baseline snapshot
    2. Apply the mutator → get a mutated snapshot
    3. Restore the engine to the mutated state
    4. Step the engine (one scheduler step)
    5. Check engine invariants
    6. Run the oracle on (mutated_snapshot, step_result)
    7. If finding → deduplicate and yield
    8. Restore to clean baseline for next iteration
```

Key features:
- **Deduplication**: Findings are keyed by `(kind, mutator_name, summary)` to avoid reporting the same bug class repeatedly
- **Configurable**: Stop on first finding, set iteration count, seed the RNG
- **Statistics**: `CampaignStats` tracks iterations, findings by kind, and elapsed time

## How to Add a New Engine

Adding support for a new engine requires writing one class that inherits from `BaseTarget`. Here's the template:

```python
# fracture/targets/sglang.py
from fracture.targets.base import BaseTarget
from fracture.targets import TargetRegistry
from fracture.snapshot import (
    Block, CacheState, SchedulerState, Snapshot, RequestState,
)
from fracture.oracles.oracle import StepResult, Violation
from fracture.targets.target import WarmupConfig

class SGLangTarget(BaseTarget):
    def __init__(self, model: str = "default-model", **kwargs):
        # Initialize the engine
        ...

    def warmup(self, config: WarmupConfig) -> None:
        # Send requests to build state
        ...

    def snapshot(self) -> Snapshot:
        # Read from SGLang's RadixCache and Scheduler
        # Translate to abstract Snapshot model
        return Snapshot(
            cache=CacheState(
                blocks=self._extract_blocks(),
                block_table=self._extract_block_table(),
                free_block_ids=self._extract_free_blocks(),
                prefix_cache=self._extract_prefix_cache(),
            ),
            scheduler=SchedulerState(
                waiting=[...],
                running=[...],
                requests={...},
            ),
            engine_specific={"radix_tree": self._serialize_radix()},
        )

    def restore(self, snapshot: Snapshot) -> None:
        # Write abstract state back to SGLang internals
        ...

    def step(self) -> StepResult:
        # Run one scheduler step
        ...

    def check_invariants(self) -> list[Violation]:
        # Check SGLang-specific invariants
        ...

# Register so it's discoverable by name
TargetRegistry.register("sglang", SGLangTarget)
```

All existing mutators, oracles, and the fuzzing loop work immediately.

## Known Bug Classes

These are real bugs discovered in production inference engines, organized by the component they affect:

### KV Cache Bugs

| Bug | Engine | Reference | Fracture Mutator |
|---|---|---|---|
| Intra-step prefix reuse: second request reads stale blocks allocated in same scheduler step | vLLM | [PR #38715](https://github.com/vllm-project/vllm/pull/38715) | `BlockSwapMutator` |
| KV tensor sharing corruption: cache groups with different block sizes share the same raw tensor | vLLM | [PR #41657](https://github.com/vllm-project/vllm/pull/41657) | `BlockCorruptMutator` |
| TOCTOU in CPU offload: cache hit found in Phase A is evicted before Phase B | vLLM | [PR #42289](https://github.com/vllm-project/vllm/pull/42289) | `PrefixEvictMutator` |
| Block boundary corruption: prefix_len == block_size causes nondeterministic output | SGLang | [#22819](https://github.com/sgl-project/sglang/issues/22819) | `PrefixCorruptMutator` |

### Scheduler Bugs

| Bug | Engine | Reference | Fracture Mutator |
|---|---|---|---|
| Empty micro-batch crash: KV-pool retraction produces zero-length tensor for CUDA kernel | SGLang | [#24252](https://github.com/sgl-project/sglang/issues/24252) | `RequestInjectMutator` |

### Bug Classes by Invariant

The `InvariantOracle` checks these structural properties:

1. **Block accounting**: `|free| + |allocated| + |prefix_cached| == |total|`
2. **No overlap**: A block cannot be both free and allocated
3. **Prefix integrity**: Every prefix cache entry points to a valid, existing block
4. **Ref count sanity**: No block has a negative reference count
5. **Scheduler consistency**: Every queued request has a corresponding `RequestState`

## Fracture vs. GRIEF

[GRIEF](https://arxiv.org/abs/2605.11202) (Zhao et al., 2026) is an API-level greybox fuzzer for LLM serving systems. It sends request traces to a live server and observes external behavior.

Fracture operates at a fundamentally different layer:

| Dimension | GRIEF | Fracture |
|---|---|---|
| **Approach** | External API request traces | Internal state snapshot + mutation |
| **State access** | Observes latency, outputs, KV events | Directly reads/writes block tables, scheduler queues, prefix caches |
| **Reachability** | Limited to states reachable via API calls | Can construct arbitrary internal states (including "impossible" ones) |
| **Reproduction** | Replay timed request traces | Restore exact snapshot + deterministic step |
| **Speed** | Requires live server per iteration | Snapshot/restore without full server restart |
| **Bug depth** | Finds bugs from realistic workload patterns | Finds bugs from deep internal state exploration |

The approaches are complementary:
- GRIEF excels at finding concurrency bugs under realistic workloads
- Fracture excels at finding state-management bugs in deep, rare configurations

## Error Messages

Fracture follows a "tell me what went wrong and how to fix it" philosophy:

```
fracture.errors.TargetNotInstalledError: VLLMTarget requires vllm to be installed.
  Install it with: pip install fracture[vllm]

fracture.errors.InvalidSnapshotError: Snapshot has 1 structural issue(s):
  Block 42 is referenced in request 'req_7' block table but not present in cache_state.blocks

  This usually means the snapshot was captured mid-step.
  Try capturing after a complete scheduler step.

fracture.errors.NoTargetFoundError: No target registered with name 'sglan'.
  Available targets: 'vllm'
  Register a custom target with fracture.targets.TargetRegistry.register().
```

## Progressive Disclosure API

The public API is designed with four levels of control:

```python
# Level 1: One line
campaign = fracture.Campaign(target=VLLMTarget(model="..."))
findings = campaign.run()

# Level 2: Compose objects
from fracture.mutators import BlockSwapMutator, ComposeMutator
mutator = ComposeMutator([BlockSwapMutator()])
campaign = fracture.Campaign(target=target, mutator=mutator)
findings = campaign.run()

# Level 4: Custom everything
class MyMutator:
    name = "custom"
    def mutate(self, snapshot, rng): ...
```

Each level adds control without requiring knowledge of the previous level.

## Tooling

- **uv** — Package management and virtual environments
- **ty** — Type checking (strict mode, configured in `pyproject.toml`)
- **ruff** — Linting and formatting (replaces flake8 + black)
- **pytest** — Testing framework

Quality gates (run before every commit):

```bash
uv run ruff check src/ tests/    # lint
uv run ruff format src/ tests/   # format
uv run ty check src/             # type check
uv run pytest                    # test
```
