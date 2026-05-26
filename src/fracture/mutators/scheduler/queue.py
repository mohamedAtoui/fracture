"""Scheduler state mutation strategies.

These mutators perturb scheduler queues and request metadata,
simulating the kinds of state drift that cause scheduling invariant
violations and delayed crashes.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from random import Random

from fracture.snapshot import RequestState, Snapshot


class InjectTarget(Enum):
    """Which scheduler queue to inject a phantom request into."""

    RUNNING = auto()
    WAITING = auto()


@dataclass
class SchedulerReorderMutator:
    """Shuffle the waiting queue order.

    Tests whether the engine's scheduling logic is robust to arbitrary
    queue orderings, or whether it depends on implicit ordering invariants
    that can be violated under concurrency.
    """

    name: str = "scheduler_reorder"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        if len(snapshot.scheduler.waiting) >= 2:
            rng.shuffle(snapshot.scheduler.waiting)
        return snapshot


@dataclass
class RequestInjectMutator:
    """Inject a phantom request into a scheduler queue.

    Creates a request that appears in the running or waiting batch but has
    no corresponding block table entry, or vice versa. This tests whether
    the engine handles inconsistencies between scheduler state and cache
    state gracefully.

    Control where the phantom lands and whether it gets blocks::

        RequestInjectMutator(target=InjectTarget.WAITING, allocate_blocks=True)
    """

    name: str = "request_inject"
    target: InjectTarget = InjectTarget.RUNNING
    allocate_blocks: bool = False

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        existing_ids = set(snapshot.scheduler.requests.keys())
        phantom_id = f"phantom_{rng.randint(0, 99999):05d}"
        while phantom_id in existing_ids:
            phantom_id = f"phantom_{rng.randint(0, 99999):05d}"

        is_running = self.target == InjectTarget.RUNNING

        snapshot.scheduler.requests[phantom_id] = RequestState(
            request_id=phantom_id,
            prompt_len=rng.choice([64, 128, 256, 512]),
            generated_len=0,
            status="running" if is_running else "waiting",
        )

        if is_running:
            pos = rng.randint(0, len(snapshot.scheduler.running))
            snapshot.scheduler.running.insert(pos, phantom_id)
        else:
            pos = rng.randint(0, len(snapshot.scheduler.waiting))
            snapshot.scheduler.waiting.insert(pos, phantom_id)

        if self.allocate_blocks:
            free = list(snapshot.cache.free_block_ids)
            if free:
                num_blocks = min(rng.randint(1, 4), len(free))
                allocated = rng.sample(free, num_blocks)
                snapshot.cache.block_table[phantom_id] = allocated
                snapshot.cache.free_block_ids -= set(allocated)

        return snapshot


@dataclass
class StatusMismatchMutator:
    """Put a request in the running queue with status="waiting" (or vice versa).

    Models the desync between a request's status field and its actual
    queue membership, which can cause the scheduler to skip the request
    or double-schedule it.
    """

    name: str = "status_mismatch"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        if not snapshot.scheduler.running:
            return snapshot
        victim = rng.choice(snapshot.scheduler.running)
        req = snapshot.scheduler.requests.get(victim)
        if req is not None:
            req.status = "waiting"
        return snapshot


@dataclass
class DuplicateRequestMutator:
    """Add the same request ID to both waiting and running queues.

    Models the duplicate-membership bug where a request appears in
    multiple queues simultaneously, causing it to be scheduled twice
    and potentially corrupting its output or KV cache.
    """

    name: str = "duplicate_request"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        if snapshot.scheduler.running:
            victim = rng.choice(snapshot.scheduler.running)
            if victim not in snapshot.scheduler.waiting:
                snapshot.scheduler.waiting.append(victim)
        elif snapshot.scheduler.waiting:
            victim = rng.choice(snapshot.scheduler.waiting)
            if victim not in snapshot.scheduler.running:
                snapshot.scheduler.running.append(victim)
        return snapshot


@dataclass
class PreemptionAccountingMutator:
    """Set stale num_cached_tokens on a request after simulated preemption.

    Models the bug where a preempted request retains its old cached token
    count. When rescheduled, the engine skips recomputing tokens it thinks
    are cached but actually lost, producing garbage output.
    """

    name: str = "preemption_accounting"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        candidates = [
            rid for rid in snapshot.scheduler.running if rid in snapshot.scheduler.requests
        ]
        if not candidates:
            return snapshot
        victim = rng.choice(candidates)
        req = snapshot.scheduler.requests[victim]
        req.num_cached_tokens = rng.randint(
            req.prompt_len // 2, req.prompt_len + req.generated_len
        )
        req.num_preemptions += 1
        return snapshot


@dataclass
class PriorityInversionMutator:
    """Increment num_preemptions but leave request behind newer arrivals.

    Models priority inversion where a frequently-preempted request should
    be prioritized but remains at the back of the waiting queue behind
    requests that have never been preempted.
    """

    name: str = "priority_inversion"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        if len(snapshot.scheduler.waiting) < 2:
            return snapshot
        victim_rid = snapshot.scheduler.waiting[0]
        req = snapshot.scheduler.requests.get(victim_rid)
        if req is None:
            return snapshot
        req.num_preemptions += rng.randint(3, 10)
        snapshot.scheduler.waiting.remove(victim_rid)
        snapshot.scheduler.waiting.append(victim_rid)
        return snapshot


@dataclass
class CompletionWithoutCleanupMutator:
    """Remove request from scheduler queues but leave blocks + block_table.

    Models the bug where a completed request's metadata is cleaned up but
    its blocks are never freed, causing a slow memory leak that eventually
    leads to OOM.
    """

    name: str = "completion_without_cleanup"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        candidates = [
            rid for rid in snapshot.scheduler.running if snapshot.cache.block_table.get(rid)
        ]
        if not candidates:
            return snapshot
        victim = rng.choice(candidates)
        snapshot.scheduler.running.remove(victim)
        if victim in snapshot.scheduler.requests:
            del snapshot.scheduler.requests[victim]
        return snapshot


@dataclass
class TokenCountCorruptionMutator:
    """Desync generated_len from actual state.

    Models the bug where the generated token counter diverges from the
    actual number of tokens in the KV cache, causing position encoding
    errors and garbled output.
    """

    name: str = "token_count_corruption"
    max_drift: int = 10

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        candidates = list(snapshot.scheduler.requests.values())
        if not candidates:
            return snapshot
        victim = rng.choice(candidates)
        drift = rng.randint(-self.max_drift, self.max_drift)
        victim.generated_len = max(0, victim.generated_len + drift)
        return snapshot


@dataclass
class ChunkBoundaryShiftMutator:
    """Shift chunk_offset to skip or repeat tokens during chunked prefill.

    Models the off-by-one bug where the chunk boundary is computed
    incorrectly, causing the engine to either skip tokens (data loss) or
    reprocess tokens (duplicate KV entries).
    """

    name: str = "chunk_boundary_shift"
    max_shift: int = 5

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        candidates = [req for req in snapshot.scheduler.requests.values() if req.prompt_len > 0]
        if not candidates:
            return snapshot
        victim = rng.choice(candidates)
        shift = rng.choice([-1, 1]) * rng.randint(1, self.max_shift)
        victim.chunk_offset = max(0, victim.chunk_offset + shift)
        return snapshot


@dataclass
class RunningExceedsCapacityMutator:
    """Add more requests to running than free blocks can support.

    Models the capacity-check bypass where the scheduler admits more
    requests than the block manager can satisfy, leading to allocation
    failures mid-step.
    """

    name: str = "running_exceeds_capacity"
    extra_requests: int = 5

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        for i in range(self.extra_requests):
            phantom_id = f"overload_{rng.randint(0, 99999):05d}_{i}"
            snapshot.scheduler.requests[phantom_id] = RequestState(
                request_id=phantom_id,
                prompt_len=rng.choice([128, 256, 512]),
                generated_len=0,
                status="running",
            )
            snapshot.scheduler.running.append(phantom_id)
        return snapshot
