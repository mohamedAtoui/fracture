"""vLLM target adapter.

Translates between vLLM's internal state (KVCacheManager, KVCacheCoordinator,
Scheduler) and Fracture's abstract Snapshot model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from vllm import LLM
from vllm.config.model import ModelDType
from vllm.sampling_params import SamplingParams
from vllm.v1.core.block_pool import BlockHashToBlockMap, BlockPool
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.request import Request, RequestStatus

from fracture.oracles.oracle import Severity, StepResult, Violation
from fracture.snapshot import (
    Block,
    CacheState,
    EngineSpecificState,
    RequestState,
    SchedulerState,
    Snapshot,
)
from fracture.targets import TargetRegistry
from fracture.targets.base import BaseTarget
from fracture.targets.target import WarmupConfig

logger = logging.getLogger(__name__)


@dataclass
class _EngineState:
    """Lazily-initialized vLLM engine internals.

    Guarantees all fields are non-None after construction, eliminating
    the need for ``assert is not None`` checks in every method.
    """

    engine: LLM
    scheduler: Scheduler
    cache_manager: KVCacheManager


class VLLMTarget(BaseTarget):
    """Target adapter for vLLM's v1 engine architecture.

    Snapshots the KVCacheManager (block tables, free pool, prefix cache)
    and the Scheduler (waiting/running queues, request metadata).

    The vLLM engine is accessed through its internal Python objects -- this
    is not an API client. The adapter directly reads and writes the
    data structures that vLLM's scheduler and cache manager maintain.

    Args:
        model: HuggingFace model name or path.
        tensor_parallel_size: Number of GPUs for tensor parallelism.
        gpu_memory_utilization: Fraction of GPU memory reserved for KV cache.
        enforce_eager: Disable CUDA graph capture for debugging.
        seed: Random seed for reproducibility.
        trust_remote_code: Allow running model code from the Hub.
        dtype: Model weight dtype (e.g. "float16", "bfloat16", "auto").
        max_model_len: Maximum sequence length the engine will handle.
    """

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-0.5B-Instruct",
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.92,
        enforce_eager: bool = False,
        seed: int = 0,
        trust_remote_code: bool = False,
        dtype: ModelDType = "auto",
        max_model_len: int | None = None,
    ) -> None:
        self._model = model
        self._tensor_parallel_size = tensor_parallel_size
        self._gpu_memory_utilization = gpu_memory_utilization
        self._enforce_eager = enforce_eager
        self._seed = seed
        self._trust_remote_code = trust_remote_code
        self._dtype = dtype
        self._max_model_len = max_model_len
        self._state: _EngineState | None = None
        self._baseline_output: list[list[int]] | None = None
        self._baseline_scheduled_tokens: int = 0
        self._baseline_scheduled_count: int = 0
        self._canary_requests: list[Request] = []

    def _ensure_engine(self) -> _EngineState:
        """Lazily initialize the vLLM engine on first use."""
        if self._state is not None:
            return self._state

        engine = LLM(
            model=self._model,
            tensor_parallel_size=self._tensor_parallel_size,
            gpu_memory_utilization=self._gpu_memory_utilization,
            enforce_eager=self._enforce_eager,
            seed=self._seed,
            trust_remote_code=self._trust_remote_code,
            dtype=self._dtype,
            max_model_len=self._max_model_len,
        )

        llm_engine = engine.llm_engine
        engine_core_client = llm_engine.engine_core
        assert isinstance(engine_core_client, InprocClient)
        engine_core: EngineCore = engine_core_client.engine_core
        assert isinstance(engine_core.scheduler, Scheduler)
        scheduler: Scheduler = engine_core.scheduler
        cache_manager: KVCacheManager = scheduler.kv_cache_manager

        self._state = _EngineState(
            engine=engine,
            scheduler=scheduler,
            cache_manager=cache_manager,
        )
        return self._state

    def warmup(self, config: WarmupConfig) -> None:
        """Run warmup requests and inject canary requests for fuzzing.

        Warmup fills the KV cache and prefix cache with realistic data.
        After warmup completes, canary requests are injected into the
        scheduler so that scheduler mutators and accounting oracles
        have active requests to work with during the fuzzing loop.
        """
        state = self._ensure_engine()
        prompts = [
            "Hello, how are you?" * (length // 20 + 1)
            for length in (config.prompt_lengths or [64, 128, 256])
        ]
        for i in range(config.num_requests):
            prompt = prompts[i % len(prompts)]
            state.engine.generate(prompt, sampling_params=None)

        # Capture baseline output for output divergence detection.
        probe_output = state.engine.generate(
            "The capital of France is",
            SamplingParams(max_tokens=16, temperature=0.0),
        )
        baseline_tokens: list[list[int]] = [list(out.outputs[0].token_ids) for out in probe_output]
        self._baseline_output = baseline_tokens

        # Inject canary requests that stay active in the scheduler.
        self._inject_canary_requests(state)

        # Compute baseline scheduling expectations from canary state.
        # Running canaries are fully prefilled (num_new_tokens == 0), so
        # schedule() skips them.  Waiting canaries would be scheduled with
        # their full prompt lengths.  We don't call schedule() here because
        # it has side effects on scheduler state and can assert on the
        # manually injected canary blocks.
        self._baseline_scheduled_tokens = sum(
            len(req.prompt_token_ids)
            for req in self._canary_requests
            if req.status == RequestStatus.WAITING
        )
        self._baseline_scheduled_count = sum(
            1 for req in self._canary_requests if req.status == RequestStatus.WAITING
        )

    def snapshot(self) -> Snapshot:
        state = self._ensure_engine()

        blocks = self._snapshot_blocks(state.cache_manager)
        block_table = self._snapshot_block_table(state.cache_manager)
        free_ids = self._snapshot_free_blocks(state.cache_manager)
        prefix_cache = self._snapshot_prefix_cache(state.cache_manager)

        cache = CacheState(
            blocks=blocks,
            block_table=block_table,
            free_block_ids=free_ids,
            prefix_cache=prefix_cache,
        )

        scheduler_state = self._snapshot_scheduler(state.scheduler)

        engine_specific = self._snapshot_engine_specific()
        if self._baseline_output is not None:
            engine_specific["baseline_output"] = self._baseline_output
        engine_specific["baseline_scheduled_tokens"] = self._baseline_scheduled_tokens
        engine_specific["baseline_scheduled_count"] = self._baseline_scheduled_count

        return Snapshot(
            cache=cache,
            scheduler=scheduler_state,
            engine_specific=engine_specific,
        )

    def restore(self, snapshot: Snapshot) -> None:
        state = self._ensure_engine()
        self._restore_block_table(state.cache_manager, snapshot.cache.block_table)
        self._restore_free_blocks(state.cache_manager, snapshot.cache.free_block_ids)
        self._restore_prefix_cache(state.cache_manager, snapshot.cache.prefix_cache)
        self._restore_ref_counts(state.cache_manager, snapshot.cache.blocks)
        self._restore_scheduler(state.scheduler, snapshot.scheduler)

    def step(self) -> StepResult:
        """Execute one scheduler step.

        Runs ``scheduler.schedule()`` to advance the engine under
        potentially corrupted state.  This is fast (~1 ms) and cannot
        hang, unlike ``generate()`` which allocates new blocks and can
        block indefinitely on corrupted state.

        Captures scheduling decisions (total tokens scheduled, request
        count) in metadata for divergence detection by the
        ``SchedulingDivergenceOracle``.
        """
        state = self._ensure_engine()
        try:
            output: SchedulerOutput = state.scheduler.schedule()
        except Exception as exc:
            return StepResult(crashed=True, exception=exc)

        return StepResult(
            crashed=False,
            metadata={
                "scheduled_tokens": output.total_num_scheduled_tokens,
                "scheduled_count": len(output.num_scheduled_tokens),
                "preempted_count": (
                    len(output.preempted_req_ids) if output.preempted_req_ids is not None else 0
                ),
            },
        )

    def check_invariants(self) -> list[Violation]:
        """Check engine-specific invariants on real vLLM internal state."""
        state = self._ensure_engine()
        violations: list[Violation] = []

        pool: BlockPool = state.cache_manager.block_pool
        free_count = pool.free_block_queue.num_free_blocks
        total_count = len(pool.blocks)
        coordinator: KVCacheCoordinator = state.cache_manager.coordinator

        allocated_count = sum(
            len(kv_blocks)
            for manager in coordinator.single_type_managers
            for kv_blocks in manager.req_to_blocks.values()
        )

        if free_count + allocated_count > total_count:
            violations.append(
                Violation(
                    invariant="engine_block_overcount",
                    detail=(
                        f"free({free_count}) + allocated({allocated_count}) = "
                        f"{free_count + allocated_count} > total({total_count})"
                    ),
                    severity=Severity.HIGH,
                )
            )

        unaccounted = total_count - free_count - allocated_count
        if unaccounted > 0:
            violations.append(
                Violation(
                    invariant="engine_block_leak",
                    detail=(
                        f"{unaccounted} blocks unaccounted: total({total_count}) - "
                        f"free({free_count}) - allocated({allocated_count})"
                    ),
                    severity=Severity.MEDIUM,
                )
            )

        return violations

    # -- Snapshot helpers (read from vLLM internals) --

    def _snapshot_blocks(self, cache_manager: KVCacheManager) -> list[Block]:
        """Extract block metadata from the KV cache manager."""
        pool: BlockPool = cache_manager.block_pool
        blocks: list[Block] = []
        kv_block: KVCacheBlock
        for kv_block in pool.blocks:
            block_hash: BlockHashWithGroupId | None = kv_block.block_hash
            content_hash: int | None = (
                int.from_bytes(block_hash, byteorder="little") if block_hash is not None else None
            )
            blocks.append(
                Block(id=kv_block.block_id, ref_count=kv_block.ref_cnt, content_hash=content_hash)
            )
        return blocks

    def _snapshot_block_table(self, cache_manager: KVCacheManager) -> dict[str, list[int]]:
        """Extract request-to-block mappings from all single-type managers."""
        coordinator: KVCacheCoordinator = cache_manager.coordinator
        table: dict[str, list[int]] = {}
        manager: SingleTypeKVCacheManager
        for manager in coordinator.single_type_managers:
            for req_id, kv_blocks in manager.req_to_blocks.items():
                block_ids = [b.block_id for b in kv_blocks]
                if req_id in table:
                    table[req_id].extend(block_ids)
                else:
                    table[req_id] = block_ids
        return table

    def _snapshot_free_blocks(self, cache_manager: KVCacheManager) -> set[int]:
        """Extract the set of free block IDs from the block pool."""
        pool: BlockPool = cache_manager.block_pool
        free_blocks: list[KVCacheBlock] = pool.free_block_queue.get_all_free_blocks()
        return {b.block_id for b in free_blocks}

    def _snapshot_prefix_cache(self, cache_manager: KVCacheManager) -> dict[int, int]:
        """Extract the prefix cache hash-to-block mapping."""
        pool: BlockPool = cache_manager.block_pool
        cache: dict[int, int] = {}
        for hash_key, blocks in pool.cached_block_hash_to_block._cache.items():
            h = int.from_bytes(hash_key, byteorder="little")
            if isinstance(blocks, KVCacheBlock):
                cache[h] = blocks.block_id
            elif isinstance(blocks, dict):
                for block in blocks.values():
                    cache[h] = block.block_id
        return cache

    def _snapshot_scheduler(self, scheduler: Scheduler) -> SchedulerState:
        """Extract scheduler queue state including accounting fields."""
        waiting: list[str] = []
        running: list[str] = []
        requests: dict[str, RequestState] = {}

        req: Request
        for req in scheduler.waiting:
            rid = str(req.request_id)
            waiting.append(rid)
            requests[rid] = RequestState(
                request_id=rid,
                prompt_len=req.num_prompt_tokens,
                generated_len=req.num_output_tokens,
                status="waiting",
                num_cached_tokens=req.num_computed_tokens,
                num_preemptions=req.num_preemptions,
            )

        for req in scheduler.running:
            rid = str(req.request_id)
            running.append(rid)
            requests[rid] = RequestState(
                request_id=rid,
                prompt_len=req.num_prompt_tokens,
                generated_len=req.num_output_tokens,
                status="running",
                num_cached_tokens=req.num_computed_tokens,
                num_preemptions=req.num_preemptions,
            )

        return SchedulerState(waiting=waiting, running=running, requests=requests)

    def _snapshot_engine_specific(self) -> EngineSpecificState:
        """Capture vLLM-specific state not in the abstract model."""
        return {"engine": "vllm", "model": self._model}

    # -- Restore helpers (write back to vLLM internals) --

    def _restore_block_table(
        self, cache_manager: KVCacheManager, block_table: dict[str, list[int]]
    ) -> None:
        coordinator: KVCacheCoordinator = cache_manager.coordinator
        pool: BlockPool = cache_manager.block_pool
        manager: SingleTypeKVCacheManager
        for manager in coordinator.single_type_managers:
            manager.req_to_blocks.clear()
            for req_id, block_ids in block_table.items():
                manager.req_to_blocks[req_id] = [pool.blocks[bid] for bid in block_ids]

    def _restore_free_blocks(self, cache_manager: KVCacheManager, free_ids: set[int]) -> None:
        pool: BlockPool = cache_manager.block_pool
        while pool.free_block_queue.num_free_blocks > 0:
            pool.free_block_queue.popleft()
        for bid in sorted(free_ids):
            pool.free_block_queue.append(pool.blocks[bid])

    def _restore_prefix_cache(
        self, cache_manager: KVCacheManager, prefix_cache: dict[int, int]
    ) -> None:
        pool: BlockPool = cache_manager.block_pool
        cache_map: BlockHashToBlockMap = pool.cached_block_hash_to_block
        cache_map._cache.clear()
        for h, block_id in prefix_cache.items():
            hash_key = BlockHashWithGroupId(
                h.to_bytes((h.bit_length() + 7) // 8 or 1, byteorder="little")
            )
            cache_map._cache[hash_key] = pool.blocks[block_id]

    def _restore_scheduler(self, scheduler: Scheduler, state: SchedulerState) -> None:
        """Restore vLLM scheduler queues and accounting fields from snapshot.

        Rebuilds the waiting and running queues using Request objects
        already known to the engine (including canary requests injected
        during warmup). Also restores accounting fields that
        ``scheduler.schedule()`` reads: ``num_computed_tokens`` and
        ``num_preemptions``.  Without this, scheduler mutators that
        corrupt token counts have no effect because the mutations are
        lost on restore.

        Requests in the snapshot that don't exist in the engine are
        skipped.
        """
        # Build lookup of live Request objects before clearing queues.
        # Include canary requests so scheduler mutations that reference
        # them can be properly restored.
        live_requests: dict[str, Request] = {str(req.request_id): req for req in scheduler.waiting}
        for req in scheduler.running:
            live_requests[str(req.request_id)] = req
        for req in self._canary_requests:
            live_requests[str(req.request_id)] = req

        # Clear and rebuild waiting queue
        waiting_reqs = list(scheduler.waiting)
        scheduler.waiting.remove_requests(waiting_reqs)
        for rid in state.waiting:
            req = live_requests.get(rid)
            if req is not None:
                scheduler.waiting.add_request(req)

        # Clear and rebuild running list
        scheduler.running.clear()
        for rid in state.running:
            req = live_requests.get(rid)
            if req is not None:
                scheduler.running.append(req)

        # Restore accounting fields that schedule() reads directly.
        # num_computed_tokens controls how many new tokens are scheduled;
        # num_preemptions affects priority and preemption decisions.
        for rid, req_state in state.requests.items():
            live_req = live_requests.get(rid)
            if live_req is None:
                continue
            live_req.num_computed_tokens = req_state.num_cached_tokens
            live_req.num_preemptions = req_state.num_preemptions

    def _inject_canary_requests(self, state: _EngineState) -> None:
        """Inject synthetic in-flight requests into the scheduler.

        Creates Request objects with realistic prompt tokens and adds them
        to the waiting and running queues so scheduler mutators and the
        accounting oracle have active requests to work with.  Also
        allocates KV cache blocks for running requests so that block table
        mutations affect realistic state.
        """
        pool: BlockPool = state.cache_manager.block_pool
        coordinator: KVCacheCoordinator = state.cache_manager.coordinator

        canary_prompts: list[list[int]] = [
            list(range(10, 74)),  # 64 tokens
            list(range(10, 138)),  # 128 tokens
            list(range(10, 266)),  # 256 tokens
            list(range(10, 42)),  # 32 tokens
            list(range(10, 106)),  # 96 tokens
        ]

        self._canary_requests.clear()

        for idx, prompt_ids in enumerate(canary_prompts):
            req = Request(
                request_id=f"canary_{idx}",
                prompt_token_ids=prompt_ids,
                sampling_params=SamplingParams(max_tokens=32, temperature=0.0),
                pooling_params=None,
            )
            self._canary_requests.append(req)

            # First 3 go to running (fully prefilled), rest to waiting.
            if idx < 3:
                req.status = RequestStatus.RUNNING
                req.num_computed_tokens = len(prompt_ids)
                state.scheduler.running.append(req)

                # Allocate blocks for running canaries.
                num_blocks = len(prompt_ids) // 16 + 1
                allocated_blocks: list[KVCacheBlock] = []
                for _ in range(min(num_blocks, pool.free_block_queue.num_free_blocks)):
                    block = pool.free_block_queue.popleft()
                    allocated_blocks.append(block)

                if allocated_blocks:
                    manager: SingleTypeKVCacheManager
                    for manager in coordinator.single_type_managers:
                        manager.req_to_blocks[req.request_id] = list(allocated_blocks)
            else:
                state.scheduler.waiting.add_request(req)

    def _restore_ref_counts(self, cache_manager: KVCacheManager, blocks: list[Block]) -> None:
        """Restore block ref counts from snapshot state.

        Without this, ref count mutations (leak, underflow) are lost
        on restore because only block table / free list / prefix cache
        are written back.
        """
        pool: BlockPool = cache_manager.block_pool
        for snapshot_block in blocks:
            if snapshot_block.id < len(pool.blocks):
                pool.blocks[snapshot_block.id].ref_cnt = snapshot_block.ref_count


TargetRegistry.register("vllm", VLLMTarget)
