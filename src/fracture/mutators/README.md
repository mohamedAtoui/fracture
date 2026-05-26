# fracture.mutators

Snapshot mutation strategies for Fracture's fuzzing loop.

## What This Package Does

Mutators take an engine-agnostic `Snapshot` and return a perturbed copy. The fuzzing loop uses mutators to create interesting (and potentially illegal) engine states that reveal bugs.

## Layout

Mutators are nested by the snapshot domain they operate on:

```
mutators/
  __init__.py          # top-level re-exports (public API unchanged)
  mutator.py           # Mutator protocol, ComposeMutator
  cache/               # KV cache domain
    block_table.py
    block_lifecycle.py
    prefix_cache.py
  scheduler/           # scheduler queue domain
    queue.py
  speculative/         # speculative decoding domain
    draft.py
  distributed/         # distributed serving domain
    transfer.py
```

## Built-in Mutators

### Cache: Block Table (`cache/block_table.py`)

| Mutator | Description |
|---|---|
| `BlockSwapMutator` | Swap two block IDs within a request's block table |
| `BlockCorruptMutator` | Replace a block ID with a free/foreign/invalid block |
| `BlockBoundaryCorruptMutator` | Corrupt the block at the block_size boundary |
| `BlockTableTruncationMutator` | Remove the last N blocks from a request |
| `BlockTableAliasMutator` | Make two requests share the same block list object |

### Cache: Block Lifecycle (`cache/block_lifecycle.py`)

| Mutator | Description |
|---|---|
| `DoubleAllocMutator` | Put an allocated block into the free pool too |
| `RefCountLeakMutator` | Increment ref_count without allocation |
| `RefCountUnderflowMutator` | Set ref_count to a negative value |
| `PoolExhaustionMutator` | Drain the free block pool |
| `StaleBlockMutator` | Remove request from scheduler, leave blocks |
| `CowViolationMutator` | Modify a shared block without copying |
| `CrossContaminationMutator` | Copy block IDs between requests |

### Cache: Prefix Cache (`cache/prefix_cache.py`)

| Mutator | Description |
|---|---|
| `PrefixCorruptMutator` | Remap prefix cache hashes to wrong blocks |
| `PrefixEvictMutator` | Remove prefix cache entries |
| `IntraStepReuseMutator` | Reuse a block allocated this step in prefix cache |
| `PrefixNamespaceCollisionMutator` | Cross-adapter prefix collision |
| `PartialPrefixEvictMutator` | Evict some blocks in a prefix chain |
| `PhantomPrefixMutator` | Add prefix entry pointing to a freed block |
| `UnboundedPrefixGrowthMutator` | Flood prefix cache with all free blocks |

### Scheduler: Queue (`scheduler/queue.py`)

| Mutator | Description |
|---|---|
| `SchedulerReorderMutator` | Shuffle the waiting queue |
| `RequestInjectMutator` | Inject a phantom request |
| `StatusMismatchMutator` | Desync request status field from queue membership |
| `DuplicateRequestMutator` | Put a request in both queues |
| `PreemptionAccountingMutator` | Set stale cached token count after preemption |
| `PriorityInversionMutator` | Bump preemption count but leave request behind |
| `CompletionWithoutCleanupMutator` | Remove from scheduler, leave blocks |
| `TokenCountCorruptionMutator` | Desync generated_len |
| `ChunkBoundaryShiftMutator` | Shift chunk_offset to skip/repeat tokens |
| `RunningExceedsCapacityMutator` | Overfill running queue |

### Speculative: Draft (`speculative/draft.py`)

| Mutator | Description |
|---|---|
| `BonusTokenMismatchMutator` | Mismatch bonus token vs KV cache |
| `PositionDesyncMutator` | Shift position_id after draft rejection |
| `RaggedAcceptanceMutator` | Different accepted_counts across batch |
| `DraftCacheDivergenceMutator` | Draft/target block table mismatch |
| `QuantNoiseAcceptanceMutator` | Over-accept due to quantization noise |

### Distributed: Transfer (`distributed/transfer.py`)

| Mutator | Description |
|---|---|
| `RankCacheDivergenceMutator` | Different prefix states per GPU rank |
| `SharedMemoryRaceMutator` | Premature transfer commit |
| `SchedulerHangMutator` | Fill running queue to cause pipeline hang |
| `TransferCorruptionMutator` | Corrupt block IDs in pending transfers |
| `ChunkPlanMismatchMutator` | Change total_chunks mid-flight |
| `StagingRingLeakMutator` | Leak transfer chunks in staging ring |

## Composition

Use `ComposeMutator` to chain multiple mutators:

```python
from fracture.mutators import ComposeMutator, BlockSwapMutator, PrefixCorruptMutator

mutator = ComposeMutator([BlockSwapMutator(), PrefixCorruptMutator()])
```

## Adding a New Mutator

See `AGENTS.md` in this directory for conventions.
