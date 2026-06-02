"""vLLM target adapter.

Translates between vLLM's internal state (KVCacheManager, KVCacheCoordinator,
Scheduler) and Fracture's abstract Snapshot model.
"""

from __future__ import annotations

from vllm import LLM, SamplingParams
from vllm.config.model import ModelDType
from vllm.v1.core.block_pool import BlockHashToBlockMap, BlockPool
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.request import Request

from fracture.oracles.oracle import Severity, StepResult, Violation
from fracture.snapshot import (
    Block,
    CacheState,
    EngineSpecificState,
    RequestState,
    SchedulerState,
    Snapshot,
)
from fracture.targets import register
from fracture.targets.base import BaseTarget
from fracture.targets.target import WarmupConfig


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
        self._engine: LLM | None = None
        self._scheduler: Scheduler | None = None
        self._cache_manager: KVCacheManager | None = None
        self._probe_prompt: str = "What is 2+2? Answer briefly:"
        self._probe_params: SamplingParams = SamplingParams(
            max_tokens=8, temperature=0.0,
        )

    def _ensure_engine(self) -> None:
        """Lazily initialize the vLLM engine on first use."""
        if self._engine is not None:
            return

        self._engine = LLM(
            model=self._model,
            tensor_parallel_size=self._tensor_parallel_size,
            gpu_memory_utilization=self._gpu_memory_utilization,
            enforce_eager=self._enforce_eager,
            seed=self._seed,
            trust_remote_code=self._trust_remote_code,
            dtype=self._dtype,
            max_model_len=self._max_model_len,
        )

        llm_engine = self._engine.llm_engine
        engine_core_client = llm_engine.engine_core
        assert isinstance(engine_core_client, InprocClient)
        engine_core: EngineCore = engine_core_client.engine_core
        assert isinstance(engine_core.scheduler, Scheduler)
        self._scheduler = engine_core.scheduler
        self._cache_manager = self._scheduler.kv_cache_manager

    def warmup(self, config: WarmupConfig) -> None:
        self._ensure_engine()
        assert self._engine is not None

        prompts = [
            "Hello, how are you?" * (length // 20 + 1)
            for length in (config.prompt_lengths or [64, 128, 256])
        ]
        for i in range(config.num_requests):
            prompt = prompts[i % len(prompts)]
            self._engine.generate(prompt, sampling_params=None)

    def snapshot(self) -> Snapshot:
        self._ensure_engine()
        assert self._cache_manager is not None
        assert self._scheduler is not None

        blocks = self._snapshot_blocks()
        block_table = self._snapshot_block_table()
        free_ids = self._snapshot_free_blocks()
        prefix_cache = self._snapshot_prefix_cache()

        cache = CacheState(
            blocks=blocks,
            block_table=block_table,
            free_block_ids=free_ids,
            prefix_cache=prefix_cache,
        )

        scheduler_state = self._snapshot_scheduler()

        return Snapshot(
            cache=cache,
            scheduler=scheduler_state,
            engine_specific=self._snapshot_engine_specific(),
        )

    def restore(self, snapshot: Snapshot) -> None:
        self._ensure_engine()
        assert self._cache_manager is not None
        self._restore_block_table(snapshot.cache.block_table)
        self._restore_free_blocks(snapshot.cache.free_block_ids)
        self._restore_prefix_cache(snapshot.cache.prefix_cache)

    def step(self) -> StepResult:
        self._ensure_engine()
        assert self._scheduler is not None
        assert self._engine is not None
        try:
            output = self._scheduler.schedule()

            # Run a short probe generation to capture output tokens.
            # This exercises the model with the (possibly corrupted)
            # KV cache, revealing output divergence caused by bad state.
            output_tokens: list[list[int]] | None = None
            try:
                probe_outputs = self._engine.generate(
                    self._probe_prompt,
                    sampling_params=self._probe_params,
                )
                output_tokens = [
                    list(o.outputs[0].token_ids)
                    for o in probe_outputs
                    if o.outputs
                ]
            except Exception:
                pass

            return StepResult(
                crashed=False,
                output_tokens=output_tokens,
                metadata={"schedule_output": str(output)},
            )
        except Exception as exc:
            return StepResult(crashed=True, exception=exc)

    def check_invariants(self) -> list[Violation]:
        """Check engine-specific invariants on real vLLM internal state."""
        self._ensure_engine()
        assert self._cache_manager is not None
        assert self._scheduler is not None
        violations: list[Violation] = []

        pool: BlockPool = self._cache_manager.block_pool
        free_count = pool.free_block_queue.num_free_blocks
        total_count = len(pool.blocks)
        coordinator: KVCacheCoordinator = self._cache_manager.coordinator

        # Count blocks currently assigned to requests
        allocated_count = 0
        manager: SingleTypeKVCacheManager
        for manager in coordinator.single_type_managers:
            for kv_blocks in manager.req_to_blocks.values():
                allocated_count += len(kv_blocks)

        # If free + allocated > total, something is wrong
        if free_count + allocated_count > total_count:
            violations.append(
                Violation(
                    invariant="engine_block_overcount",
                    detail=(
                        f"Engine reports {free_count} free + {allocated_count} "
                        f"allocated = {free_count + allocated_count} but only "
                        f"{total_count} blocks exist"
                    ),
                    severity=Severity.HIGH,
                )
            )

        return violations

    # -- Snapshot helpers (read from vLLM internals) --

    def _snapshot_blocks(self) -> list[Block]:
        """Extract block metadata from the KV cache manager."""
        assert self._cache_manager is not None
        pool: BlockPool = self._cache_manager.block_pool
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

    def _snapshot_block_table(self) -> dict[str, list[int]]:
        """Extract request-to-block mappings from all single-type managers."""
        assert self._cache_manager is not None
        coordinator: KVCacheCoordinator = self._cache_manager.coordinator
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

    def _snapshot_free_blocks(self) -> set[int]:
        """Extract the set of free block IDs from the block pool."""
        assert self._cache_manager is not None
        pool: BlockPool = self._cache_manager.block_pool
        free_blocks: list[KVCacheBlock] = pool.free_block_queue.get_all_free_blocks()
        return {b.block_id for b in free_blocks}

    def _snapshot_prefix_cache(self) -> dict[int, int]:
        """Extract the prefix cache hash-to-block mapping."""
        assert self._cache_manager is not None
        pool: BlockPool = self._cache_manager.block_pool
        cache: dict[int, int] = {}
        for hash_key, blocks in pool.cached_block_hash_to_block._cache.items():
            h = int.from_bytes(hash_key, byteorder="little")
            if isinstance(blocks, KVCacheBlock):
                cache[h] = blocks.block_id
            elif isinstance(blocks, dict):
                for block in blocks.values():
                    cache[h] = block.block_id
        return cache

    def _snapshot_scheduler(self) -> SchedulerState:
        """Extract scheduler queue state."""
        assert self._scheduler is not None
        waiting: list[str] = []
        running: list[str] = []
        requests: dict[str, RequestState] = {}

        req: Request
        for req in self._scheduler.waiting:
            rid = str(req.request_id)
            waiting.append(rid)
            requests[rid] = RequestState(
                request_id=rid,
                prompt_len=req.num_prompt_tokens,
                generated_len=req.num_output_tokens,
                status="waiting",
            )

        for req in self._scheduler.running:
            rid = str(req.request_id)
            running.append(rid)
            requests[rid] = RequestState(
                request_id=rid,
                prompt_len=req.num_prompt_tokens,
                generated_len=req.num_output_tokens,
                status="running",
            )

        return SchedulerState(waiting=waiting, running=running, requests=requests)

    def _snapshot_engine_specific(self) -> EngineSpecificState:
        """Capture vLLM-specific state not in the abstract model."""
        return {"engine": "vllm", "model": self._model}

    # -- Restore helpers (write back to vLLM internals) --

    def _restore_block_table(self, block_table: dict[str, list[int]]) -> None:
        assert self._cache_manager is not None
        coordinator: KVCacheCoordinator = self._cache_manager.coordinator
        pool: BlockPool = self._cache_manager.block_pool
        manager: SingleTypeKVCacheManager
        for manager in coordinator.single_type_managers:
            manager.req_to_blocks.clear()
            for req_id, block_ids in block_table.items():
                manager.req_to_blocks[req_id] = [pool.blocks[bid] for bid in block_ids]

    def _restore_free_blocks(self, free_ids: set[int]) -> None:
        assert self._cache_manager is not None
        pool: BlockPool = self._cache_manager.block_pool
        while pool.free_block_queue.num_free_blocks > 0:
            pool.free_block_queue.popleft()
        for bid in sorted(free_ids):
            pool.free_block_queue.append(pool.blocks[bid])

    def _restore_prefix_cache(self, prefix_cache: dict[int, int]) -> None:
        assert self._cache_manager is not None
        pool: BlockPool = self._cache_manager.block_pool
        cache_map: BlockHashToBlockMap = pool.cached_block_hash_to_block
        cache_map._cache.clear()
        for h, block_id in prefix_cache.items():
            hash_key = BlockHashWithGroupId(
                h.to_bytes((h.bit_length() + 7) // 8 or 1, byteorder="little")
            )
            cache_map._cache[hash_key] = pool.blocks[block_id]


register("vllm", VLLMTarget)
