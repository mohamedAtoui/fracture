"""vLLM target adapter.

Translates between vLLM's internal state (KVCacheManager, KVCacheCoordinator,
Scheduler) and Fracture's abstract Snapshot model.

Requires vllm >= 0.18.0. Install with::

    pip install fracture[vllm]
"""

from __future__ import annotations

from vllm import LLM
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.scheduler import Scheduler

from fracture.oracles.oracle import StepResult, Violation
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

EngineKwargValue = str | int | float | bool | None


class VLLMTarget(BaseTarget):
    """Target adapter for vLLM's v1 engine architecture.

    Snapshots the KVCacheManager (block tables, free pool, prefix cache)
    and the Scheduler (waiting/running queues, request metadata).

    The vLLM engine is accessed through its internal Python objects -- this
    is not an API client. The adapter directly reads and writes the
    data structures that vLLM's scheduler and cache manager maintain.

    Args:
        model: HuggingFace model name or path.
        engine_kwargs: Extra keyword arguments passed to the vLLM engine init.
    """

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-0.5B-Instruct",
        **engine_kwargs: EngineKwargValue,
    ) -> None:
        self._model = model
        self._engine_kwargs = engine_kwargs
        self._engine: LLM | None = None
        self._scheduler: Scheduler | None = None
        self._cache_manager: KVCacheManager | None = None

    def _ensure_engine(self) -> None:
        """Lazily initialize the vLLM engine on first use."""
        if self._engine is not None:
            return

        self._engine = LLM(model=self._model, **self._engine_kwargs)

        llm_engine = self._engine.llm_engine
        self._scheduler = llm_engine.scheduler
        self._cache_manager = llm_engine.scheduler.kv_cache_manager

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
        try:
            output = self._scheduler.schedule()
            return StepResult(
                crashed=False,
                metadata={"schedule_output": str(output)},
            )
        except Exception as exc:
            return StepResult(crashed=True, exception=exc)

    def check_invariants(self) -> list[Violation]:
        self._ensure_engine()
        violations: list[Violation] = []
        return violations

    # -- Snapshot helpers (read from vLLM internals) --

    def _snapshot_blocks(self) -> list[Block]:
        """Extract block metadata from the KV cache manager."""
        assert self._cache_manager is not None
        blocks: list[Block] = []
        if hasattr(self._cache_manager, "block_pool"):
            pool = self._cache_manager.block_pool
            for i in range(pool.num_blocks):
                ref_count = pool.ref_counts[i] if hasattr(pool, "ref_counts") else 0
                if hasattr(pool, "content_hashes"):
                    content_hash = pool.content_hashes.get(i)
                else:
                    content_hash = None
                blocks.append(Block(id=i, ref_count=ref_count, content_hash=content_hash))
        return blocks

    def _snapshot_block_table(self) -> dict[str, list[int]]:
        """Extract request-to-block mappings."""
        assert self._cache_manager is not None
        table: dict[str, list[int]] = {}
        if hasattr(self._cache_manager, "req_to_blocks"):
            for req_id, block_ids in self._cache_manager.req_to_blocks.items():
                table[str(req_id)] = list(block_ids)
        return table

    def _snapshot_free_blocks(self) -> set[int]:
        """Extract the set of free block IDs from the block pool."""
        assert self._cache_manager is not None
        if hasattr(self._cache_manager, "block_pool"):
            pool = self._cache_manager.block_pool
            if hasattr(pool, "free_block_queue"):
                return set(pool.free_block_queue)
        return set()

    def _snapshot_prefix_cache(self) -> dict[int, int]:
        """Extract the prefix cache hash-to-block mapping."""
        assert self._cache_manager is not None
        cache: dict[int, int] = {}
        if hasattr(self._cache_manager, "coordinator"):
            coordinator = self._cache_manager.coordinator
            if hasattr(coordinator, "cached_block_hash_to_block"):
                for h, block_id in coordinator.cached_block_hash_to_block.items():
                    cache[int(h)] = int(block_id) if not isinstance(block_id, int) else block_id
        return cache

    def _snapshot_scheduler(self) -> SchedulerState:
        """Extract scheduler queue state."""
        assert self._scheduler is not None
        waiting: list[str] = []
        running: list[str] = []
        requests: dict[str, RequestState] = {}

        if hasattr(self._scheduler, "waiting"):
            for req in self._scheduler.waiting:
                rid = str(getattr(req, "request_id", id(req)))
                waiting.append(rid)
                requests[rid] = RequestState(
                    request_id=rid,
                    prompt_len=getattr(req, "prompt_len", 0),
                    generated_len=getattr(req, "num_generated_tokens", 0),
                    status="waiting",
                )

        if hasattr(self._scheduler, "running"):
            for req in self._scheduler.running:
                rid = str(getattr(req, "request_id", id(req)))
                running.append(rid)
                requests[rid] = RequestState(
                    request_id=rid,
                    prompt_len=getattr(req, "prompt_len", 0),
                    generated_len=getattr(req, "num_generated_tokens", 0),
                    status="running",
                )

        return SchedulerState(waiting=waiting, running=running, requests=requests)

    def _snapshot_engine_specific(self) -> EngineSpecificState:
        """Capture vLLM-specific state not in the abstract model."""
        return {"engine": "vllm", "model": self._model}

    # -- Restore helpers (write back to vLLM internals) --

    def _restore_block_table(self, block_table: dict[str, list[int]]) -> None:
        assert self._cache_manager is not None
        if hasattr(self._cache_manager, "req_to_blocks"):
            self._cache_manager.req_to_blocks.clear()
            for req_id, block_ids in block_table.items():
                self._cache_manager.req_to_blocks[req_id] = list(block_ids)

    def _restore_free_blocks(self, free_ids: set[int]) -> None:
        assert self._cache_manager is not None
        if hasattr(self._cache_manager, "block_pool"):
            pool = self._cache_manager.block_pool
            if hasattr(pool, "free_block_queue"):
                pool.free_block_queue.clear()
                pool.free_block_queue.extend(sorted(free_ids))

    def _restore_prefix_cache(self, prefix_cache: dict[int, int]) -> None:
        assert self._cache_manager is not None
        if hasattr(self._cache_manager, "coordinator"):
            coordinator = self._cache_manager.coordinator
            if hasattr(coordinator, "cached_block_hash_to_block"):
                coordinator.cached_block_hash_to_block.clear()
                coordinator.cached_block_hash_to_block.update(prefix_cache)


register("vllm", VLLMTarget)
