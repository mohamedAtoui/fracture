"""SGLang target adapter.

Translates between SGLang's internal state (RadixCache, Scheduler,
ReqToTokenPool) and Fracture's abstract Snapshot model.

SGLang uses a radix-tree prefix cache (vs vLLM's hash-based flat pool),
per-token memory mapping (ReqToTokenPool tensor vs block table), and
a waiting_queue + running_batch structure (vs vLLM's RequestQueue + running list).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache, TreeNode
from sglang.srt.sampling.sampling_params import SamplingParams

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
    """Lazily-initialized SGLang engine internals.

    Guarantees all fields are non-None after construction, eliminating
    the need for assert-is-not-None checks.
    """

    engine: Engine
    scheduler: Scheduler
    radix_cache: RadixCache
    req_to_token_pool: ReqToTokenPool
    token_allocator: BaseTokenToKVPoolAllocator


class SGLangTarget(BaseTarget):
    """Target adapter for SGLang's serving engine.

    Snapshots the RadixCache (tree-based prefix cache), ReqToTokenPool
    (per-token KV cache mapping), and Scheduler (waiting_queue + running_batch).

    Like VLLMTarget, this adapter directly reads and writes SGLang's
    internal Python objects -- not an API client.

    Args:
        model: HuggingFace model name or path.
        tp_size: Number of GPUs for tensor parallelism.
        mem_fraction: Fraction of GPU memory reserved for KV cache.
        page_size: Radix cache page size (default 1).
        disable_radix_cache: Disable prefix caching for testing.
    """

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-0.5B-Instruct",
        tp_size: int = 1,
        mem_fraction: float = 0.88,
        page_size: int = 1,
        disable_radix_cache: bool = False,
    ) -> None:
        self._model = model
        self._tp_size = tp_size
        self._mem_fraction = mem_fraction
        self._page_size = page_size
        self._disable_radix_cache = disable_radix_cache
        self._state: _EngineState | None = None
        self._baseline_output: list[list[int]] | None = None
        self._canary_requests: list[Req] = []

    def _ensure_engine(self) -> _EngineState:
        """Lazily initialize the SGLang engine on first use."""
        if self._state is not None:
            return self._state

        engine = Engine(
            model_path=self._model,
            tp_size=self._tp_size,
            mem_fraction_static=self._mem_fraction,
            page_size=self._page_size,
            disable_radix_cache=self._disable_radix_cache,
        )

        # Access the internal scheduler from the engine.
        # SGLang's Engine wraps a Scheduler in its runtime.
        scheduler: Scheduler = engine.tokenizer_manager.scheduler
        radix_cache: RadixCache = scheduler.tree_cache
        assert isinstance(radix_cache, RadixCache), (
            f"Expected RadixCache, got {type(radix_cache).__name__}"
        )
        req_to_token_pool: ReqToTokenPool = scheduler.req_to_token_pool
        token_allocator: BaseTokenToKVPoolAllocator = scheduler.token_to_kv_pool_allocator

        self._state = _EngineState(
            engine=engine,
            scheduler=scheduler,
            radix_cache=radix_cache,
            req_to_token_pool=req_to_token_pool,
            token_allocator=token_allocator,
        )
        return self._state

    def warmup(self, config: WarmupConfig) -> None:
        """Run warmup requests and inject canary requests.

        Fills the radix cache with prefix data and populates the
        scheduler queues with active requests for fuzzing.
        """
        state = self._ensure_engine()

        prompts = [
            "Hello, how are you?" * (length // 20 + 1)
            for length in (config.prompt_lengths or [64, 128, 256])
        ]
        for i in range(config.num_requests):
            prompt = prompts[i % len(prompts)]
            state.engine.generate(prompt)

        # Capture baseline output for divergence detection.
        probe_output = state.engine.generate(
            "The capital of France is",
            SamplingParams(max_new_tokens=16, temperature=0.0),
        )
        self._baseline_output = [list(out["token_ids"]) for out in probe_output]

        self._inject_canary_requests(state)

    def snapshot(self) -> Snapshot:
        """Capture SGLang engine state as an abstract Snapshot."""
        state = self._ensure_engine()

        blocks = self._snapshot_blocks(state)
        block_table = self._snapshot_block_table(state)
        free_ids = self._snapshot_free_pages(state)
        prefix_cache = self._snapshot_prefix_cache(state)

        cache = CacheState(
            blocks=blocks,
            block_table=block_table,
            free_block_ids=free_ids,
            prefix_cache=prefix_cache,
        )

        scheduler_state = self._snapshot_scheduler(state.scheduler)

        engine_specific: EngineSpecificState = {
            "engine": "sglang",
            "model": self._model,
        }
        if self._baseline_output is not None:
            engine_specific["baseline_output"] = self._baseline_output

        return Snapshot(
            cache=cache,
            scheduler=scheduler_state,
            engine_specific=engine_specific,
        )

    def restore(self, snapshot: Snapshot) -> None:
        """Restore SGLang engine to a previously captured or mutated state."""
        state = self._ensure_engine()
        self._restore_token_pool(state, snapshot.cache.block_table)
        self._restore_free_pages(state, snapshot.cache.free_block_ids)
        self._restore_scheduler(state.scheduler, snapshot.scheduler)

    def step(self) -> StepResult:
        """Execute one scheduler step via get_next_batch_to_run().

        This is SGLang's equivalent of vLLM's schedule(). It selects
        the next batch (prefill or decode) and returns scheduling decisions
        without running the model forward pass.
        """
        state = self._ensure_engine()
        try:
            batch: ScheduleBatch | None = state.scheduler.get_next_batch_to_run()
        except Exception as exc:
            return StepResult(crashed=True, exception=exc)

        scheduled_count = batch.batch_size() if batch is not None else 0
        return StepResult(
            crashed=False,
            metadata={
                "scheduled_count": scheduled_count,
                "has_batch": batch is not None,
            },
        )

    def check_invariants(self) -> list[Violation]:
        """Check SGLang-specific structural invariants."""
        state = self._ensure_engine()
        violations: list[Violation] = []

        # Check for radix cache tree integrity
        self._check_radix_tree_integrity(state.radix_cache.root_node, violations)

        # Check token allocator consistency
        free_pages = (
            len(state.token_allocator.free_pages)
            if state.token_allocator.free_pages is not None
            else 0
        )
        release_pages = (
            len(state.token_allocator.release_pages)
            if state.token_allocator.release_pages is not None
            else 0
        )
        total_pages = state.token_allocator.size

        accounted_pages = free_pages + release_pages
        if accounted_pages > total_pages:
            violations.append(
                Violation(
                    invariant="sglang_page_overcount",
                    detail=(
                        f"free_pages({free_pages}) + release_pages({release_pages}) "
                        f"= {accounted_pages} > total({total_pages})"
                    ),
                    severity=Severity.HIGH,
                )
            )

        return violations

    # -- Snapshot helpers --

    def _snapshot_blocks(self, state: _EngineState) -> list[Block]:
        """Extract block/page metadata from the token allocator.

        SGLang uses per-token allocation, so each 'block' here corresponds
        to a page in the token-to-KV-pool allocator.
        """
        total_pages = state.token_allocator.size
        free_set: set[int] = set()
        if state.token_allocator.free_pages is not None:
            free_set = set(state.token_allocator.free_pages.tolist())
        if state.token_allocator.release_pages is not None:
            free_set.update(state.token_allocator.release_pages.tolist())

        return [
            Block(
                id=page_id,
                ref_count=0 if page_id in free_set else 1,
            )
            for page_id in range(total_pages)
        ]

    def _snapshot_block_table(self, state: _EngineState) -> dict[str, list[int]]:
        """Extract request-to-token mapping from ReqToTokenPool.

        SGLang stores a 2D tensor (req_pool_idx x max_context_len) mapping
        each request slot to token KV cache indices. We extract the
        non-zero entries for each active request.
        """
        table: dict[str, list[int]] = {}

        # Running batch requests have req_pool_idx set
        for req in state.scheduler.running_batch.reqs:
            if req.req_pool_idx is not None:
                token_indices = state.req_to_token_pool.req_to_token[req.req_pool_idx]
                num_tokens = len(req.origin_input_ids) + len(req.output_ids)
                indices = token_indices[:num_tokens].tolist()
                table[req.rid] = indices

        # Waiting queue requests have prefix_indices (Tensor or list)
        for req in state.scheduler.waiting_queue:
            prefix = req.prefix_indices
            if isinstance(prefix, torch.Tensor) and len(prefix) > 0:
                table[req.rid] = prefix.tolist()

        return table

    def _snapshot_free_pages(self, state: _EngineState) -> set[int]:
        """Extract free page IDs from the token allocator."""
        free_set: set[int] = set()
        if state.token_allocator.free_pages is not None:
            free_set.update(state.token_allocator.free_pages.tolist())
        if state.token_allocator.release_pages is not None:
            free_set.update(state.token_allocator.release_pages.tolist())
        return free_set

    def _snapshot_prefix_cache(self, state: _EngineState) -> dict[int, int]:
        """Extract prefix cache entries from the radix tree.

        Walks the radix tree and maps each node's token hash to its
        KV cache page indices. Since Fracture's PrefixCache is
        hash → block_id, we use the node ID as the block ID proxy.
        """
        cache: dict[int, int] = {}
        self._walk_radix_tree(state.radix_cache.root_node, cache)
        return cache

    def _walk_radix_tree(self, node: TreeNode, cache: dict[int, int]) -> None:
        """Recursively walk the radix tree to extract cached entries."""
        if node.value is not None and isinstance(node.value, torch.Tensor) and len(node.value) > 0:
            # Use the node ID as a content hash proxy
            node_hash = hash(tuple(node.key)) if node.key else 0
            # Map hash to the first page in this node's value tensor
            first_page = node.value[0].item()
            cache[node_hash] = first_page

        for child in node.children.values():
            self._walk_radix_tree(child, cache)

    def _snapshot_scheduler(self, scheduler: Scheduler) -> SchedulerState:
        """Extract scheduler queue state."""
        waiting: list[str] = []
        running: list[str] = []
        requests: dict[str, RequestState] = {}

        for req in scheduler.waiting_queue:
            waiting.append(req.rid)
            requests[req.rid] = RequestState(
                request_id=req.rid,
                prompt_len=len(req.origin_input_ids),
                generated_len=len(req.output_ids),
                status="waiting",
            )

        for req in scheduler.running_batch.reqs:
            running.append(req.rid)
            requests[req.rid] = RequestState(
                request_id=req.rid,
                prompt_len=len(req.origin_input_ids),
                generated_len=len(req.output_ids),
                status="running",
            )

        return SchedulerState(waiting=waiting, running=running, requests=requests)

    # -- Restore helpers --

    def _restore_token_pool(
        self, state: _EngineState, block_table: dict[str, list[int]]
    ) -> None:
        """Restore request-to-token mappings in ReqToTokenPool.

        Writes the token indices back into the 2D tensor for each
        request that has a live req_pool_idx.
        """
        for req in state.scheduler.running_batch.reqs:
            if req.rid in block_table and req.req_pool_idx is not None:
                indices = block_table[req.rid]
                device = state.req_to_token_pool.device
                token_tensor = torch.tensor(
                    indices, dtype=torch.int32, device=device,
                )
                max_len = state.req_to_token_pool.max_context_len
                num_to_write = min(len(indices), max_len)
                pool_row = state.req_to_token_pool.req_to_token
                pool_row[req.req_pool_idx, :num_to_write] = (
                    token_tensor[:num_to_write]
                )

    def _restore_free_pages(self, state: _EngineState, free_ids: set[int]) -> None:
        """Restore free page set in the token allocator."""
        device = state.token_allocator.device
        state.token_allocator.free_pages = torch.tensor(
            sorted(free_ids), dtype=torch.int64, device=device
        )
        state.token_allocator.release_pages = torch.empty(
            (0,), dtype=torch.int64, device=device
        )

    def _restore_scheduler(self, scheduler: Scheduler, state: SchedulerState) -> None:
        """Restore SGLang scheduler queues from snapshot.

        Rebuilds waiting_queue and running_batch.reqs using live Req
        objects already in the engine.
        """
        live_requests: dict[str, Req] = {req.rid: req for req in scheduler.waiting_queue}
        for req in scheduler.running_batch.reqs:
            live_requests[req.rid] = req
        for req in self._canary_requests:
            live_requests[req.rid] = req

        # Rebuild waiting queue
        scheduler.waiting_queue = [
            live_requests[rid]
            for rid in state.waiting
            if rid in live_requests
        ]

        # Rebuild running batch
        running_reqs = [
            live_requests[rid]
            for rid in state.running
            if rid in live_requests
        ]
        scheduler.running_batch = ScheduleBatch(reqs=running_reqs, batch_is_full=False)

    def _inject_canary_requests(self, state: _EngineState) -> None:
        """Inject synthetic requests into the scheduler for fuzzing.

        Creates Req objects with realistic prompts and adds them to
        the waiting queue and running batch so scheduler mutators
        have active requests to work with.
        """
        canary_prompts: list[list[int]] = [
            list(range(10, 74)),   # 64 tokens
            list(range(10, 138)),  # 128 tokens
            list(range(10, 266)),  # 256 tokens
            list(range(10, 42)),   # 32 tokens
            list(range(10, 106)),  # 96 tokens
        ]

        self._canary_requests.clear()

        for idx, prompt_ids in enumerate(canary_prompts):
            req = Req(
                rid=f"canary_{idx}",
                origin_input_text="canary prompt",
                origin_input_ids=prompt_ids,
                sampling_params=SamplingParams(max_new_tokens=32, temperature=0.0),
            )
            self._canary_requests.append(req)

            if idx < 3:
                # Add to running batch (simulate already-prefilled requests)
                req.output_ids = []
                req.fill_ids = list(prompt_ids)
                state.scheduler.running_batch.reqs.append(req)
            else:
                # Add to waiting queue
                state.scheduler.waiting_queue.append(req)

    def _check_radix_tree_integrity(self, node: TreeNode, violations: list[Violation]) -> None:
        """Recursively check radix tree structural integrity."""
        # Check for negative lock_ref
        if node.lock_ref < 0:
            violations.append(
                Violation(
                    invariant="sglang_negative_lock_ref",
                    detail=f"TreeNode {node.id} has lock_ref={node.lock_ref}",
                    severity=Severity.HIGH,
                )
            )

        # Check parent-child consistency
        for _child_key, child in node.children.items():
            if child.parent is not node:
                violations.append(
                    Violation(
                        invariant="sglang_broken_parent_link",
                        detail=(
                            f"TreeNode {child.id} parent is "
                            f"{child.parent.id if child.parent else None}"
                            f", expected {node.id}"
                        ),
                        severity=Severity.CRITICAL,
                    )
                )
            self._check_radix_tree_integrity(child, violations)


TargetRegistry.register("sglang", SGLangTarget)
