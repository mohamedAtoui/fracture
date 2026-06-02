# External Attack Vectors for Fracture Findings

## Summary

Fracture's internal state fuzzing models corruption patterns that are **directly reachable**
from external inputs via known vLLM bugs. The following CVEs and bug reports demonstrate
that the corruption patterns our mutators inject have real external triggers.

## 1. Intra-Step Prefix Cache TOCTOU (vLLM #38715)

**External trigger**: Two concurrent requests sharing a prompt prefix.

**Mechanism**: When two requests share a prefix and are scheduled in the same step,
`allocate_slots()` calls `cache_blocks()` at scheduling time, ahead of the GPU forward
pass. The second request finds the first request's blocks in the prefix cache and reads
stale (uninitialized) memory.

**Fracture mutators that model this**:
- `StaleBlockMutator` — simulates reading from blocks with stale KV data
- `PrefixCorruptMutator` — corrupts prefix cache entries
- `IntraStepReuseMutator` — models the exact intra-step reuse pattern

**Status**: Fixed in vLLM via `cached_blocks_this_step` guard in `SingleTypeKVCacheManager`.
But the FIX is in our version (0.21.0) — the architectural weakness (no block integrity
validation) that we detect is still present.

## 2. FA2 Stale Block Table Entries (vLLM #42494)

**External trigger**: Normal sequence of API requests causing preemption + reallocation.

**Mechanism**: FlashAttention2's paged-KV kernel reads stale block-table tail entries
after a request is preempted and its blocks are freed/reallocated to another request.
The kernel doesn't check block validity, reading KV data from a different user's request.

**Fracture mutators that model this**:
- `BlockCorruptMutator` — writes incorrect block IDs into the block table
- `BlockSwapMutator` — swaps block mappings between requests
- `CrossContaminationMutator` — cross-request block table contamination

**Status**: Open as of May 2026.

## 3. KV Cache Tensor Sharing Across Block Sizes (vLLM #41657)

**External trigger**: A simple "Hello" prompt to certain model configurations.

**Mechanism**: In hybrid KV cache layouts (speculative decoding), different KV cache
groups with different `block_size` values share the same raw `KVCacheTensor`. This
causes one group's writes to corrupt another group's data.

**Fracture mutators that model this**:
- `BlockBoundaryCorruptMutator` — corrupts block boundary metadata
- `CowViolationMutator` — models copy-on-write violations where shared memory is modified

**Status**: Open PR as of May 2026.

## 4. CPU Offload TOCTOU (vLLM #42289 / #39702)

**External trigger**: High request volume causing CPU cache to fill, triggering LRU eviction.

**Mechanism**: TOCTOU race between `get_num_new_matched_tokens()` (Phase A) and
`update_state_after_alloc()` (Phase B) in `SimpleCPUOffloadScheduler`. Between the two
phases, LRU eviction can free the matched blocks, causing an assertion failure and crash.

**Fracture mutators that model this**:
- `PrefixEvictMutator` — evicts prefix cache entries mid-operation
- `PoolExhaustionMutator` — simulates memory pressure that triggers eviction

**Status**: Open PR as of May 2026.

## 5. Mamba State Corruption from Stale Block References (vLLM #37728)

**External trigger**: Preemption of Mamba-based model requests during inference.

**Mechanism**: After a request is preempted and its blocks freed, the Mamba state
machine continues to reference the stale block table entries, reading corrupted
state from the freed (and potentially reallocated) blocks.

**Fracture mutators that model this**:
- `StaleBlockMutator` — simulates stale block references
- `CompletionWithoutCleanupMutator` — models incomplete cleanup after preemption

**Status**: Fixed in vLLM, but demonstrates the pattern.

## 6. KV Block Corruption in Base Scheduler (vLLM #39146)

**External trigger**: Normal inference with temperature=0, WITHOUT prefix caching enabled.

**Mechanism**: Non-deterministic output at temperature=0, indicating KV block corruption
even without the prefix caching code path. Suggests corruption in the base scheduler's
block management.

**Fracture finding correlation**: Our INVARIANT_VIOLATION findings show blocks becoming
orphaned (neither free, allocated, nor in prefix cache) after `schedule()`. This matches
the symptom described in #39146.

**Status**: Open as of April 2026.

## 7. CVE-2025-47277: RCE via KV Cache Transfer (GHSA-hjq4-87xh-g4fv)

**External trigger**: Network-accessible PyNcclPipe endpoint.

**Mechanism**: Pickle deserialization of attacker-controlled data in the KV cache transfer
service. This is a CVSS 9.8 Critical vulnerability that demonstrates KV cache operations
are a viable attack surface.

**Relevance to Fracture**: While this CVE targets the network interface rather than the
cache internals, it demonstrates that KV cache operations are a real attack surface and
that vLLM's security model for KV cache integrity is incomplete.

## 8. CVE-2026-7141: Uninitialized Mamba KV Block

**External trigger**: Remote API request to model with Mamba layers.

**Mechanism**: `has_mamba_layers` function in `kv_cache_interface.py` can leave KV blocks
uninitialized, causing the engine to read uninitialized GPU memory.

**Fracture mutators that model this**:
- `StaleBlockMutator` — simulates reading from uninitialized/stale blocks
- `BlockCorruptMutator` — models arbitrary block content corruption

**Status**: Fixed in vLLM > 0.19.0.

## Conclusion

**6 of 8 known vLLM KV cache vulnerabilities (2025-2026) produce corruption patterns
that Fracture's mutators directly model.** This validates the threat model: internal
state corruption is not hypothetical — it occurs in production from normal API request
patterns, preemption, prefix sharing, and speculative decoding. Fracture's contribution
is a systematic framework that can proactively discover these patterns before they
manifest as user-visible bugs.
