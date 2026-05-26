"""Scheduler state mutation strategies.

These mutators perturb scheduler queues and request metadata,
simulating the kinds of state drift that cause scheduling invariant
violations and delayed crashes.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from random import Random

from fracture.types import RequestState, Snapshot


@dataclass
class SchedulerReorderMutator:
    """Shuffle the waiting queue order.

    Tests whether the engine's scheduling logic is robust to arbitrary
    queue orderings, or whether it depends on implicit ordering invariants
    that can be violated under concurrency.
    """

    name: str = "scheduler_reorder"

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        s = copy.deepcopy(snapshot)
        if len(s.scheduler.waiting) >= 2:
            rng.shuffle(s.scheduler.waiting)
        return s


@dataclass
class RequestInjectMutator:
    """Inject a phantom request into the scheduler's running set.

    Creates a request that appears in the running batch but has no
    corresponding block table entry, or vice versa. This tests whether
    the engine handles inconsistencies between scheduler state and
    cache state gracefully.
    """

    name: str = "request_inject"
    inject_to_running: bool = True
    create_block_table: bool = False

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        s = copy.deepcopy(snapshot)

        existing_ids = set(s.scheduler.requests.keys())
        phantom_id = f"phantom_{rng.randint(0, 99999):05d}"
        while phantom_id in existing_ids:
            phantom_id = f"phantom_{rng.randint(0, 99999):05d}"

        s.scheduler.requests[phantom_id] = RequestState(
            request_id=phantom_id,
            prompt_len=rng.choice([64, 128, 256, 512]),
            generated_len=0,
            status="running" if self.inject_to_running else "waiting",
        )

        if self.inject_to_running:
            pos = rng.randint(0, len(s.scheduler.running))
            s.scheduler.running.insert(pos, phantom_id)
        else:
            pos = rng.randint(0, len(s.scheduler.waiting))
            s.scheduler.waiting.insert(pos, phantom_id)

        if self.create_block_table:
            free = list(s.cache.free_block_ids)
            if free:
                num_blocks = min(rng.randint(1, 4), len(free))
                allocated = rng.sample(free, num_blocks)
                s.cache.block_table[phantom_id] = allocated
                s.cache.free_block_ids -= set(allocated)

        return s
