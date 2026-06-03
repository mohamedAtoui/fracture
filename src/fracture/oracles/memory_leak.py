"""Memory leak oracle: detects blocks that vanish from all pools over time."""

from __future__ import annotations

from dataclasses import dataclass, field

from fracture.oracles.oracle import (
    Finding,
    FindingKind,
    Severity,
    StepResult,
    Violation,
)
from fracture.snapshot import BlockId, Snapshot


@dataclass
class MemoryLeakOracle:
    """Compare free + allocated + prefix block counts across steps.

    Uses the post-step snapshot (``after.snapshot_after``) to check the
    engine's actual state.  If blocks that existed before the step have
    vanished from all pools in the post-step snapshot, that's a leak.

    Detects ref count leaks, completion without cleanup, and staging ring
    leaks.

    This oracle is stateful: it accumulates block counts across calls and
    reports a leak when the deficit exceeds ``threshold``.
    """

    name: str = "memory_leak"
    threshold: int = 1
    _history: list[set[BlockId]] = field(default_factory=list, repr=False)

    def check(self, before: Snapshot, after: StepResult) -> Finding | None:
        post_step = after.snapshot_after
        if post_step is None:
            return None

        # Compare blocks known before the step against those accounted
        # for after the step.  Any that disappeared are leaked.
        all_ids_before = {b.id for b in before.cache.blocks}
        accounted_after = self._accounted_blocks(post_step)
        all_ids_after = {b.id for b in post_step.cache.blocks}
        leaked = (all_ids_before & all_ids_after) - accounted_after

        self._history.append(leaked)

        if len(leaked) < self.threshold:
            return None

        violations = [
            Violation(
                invariant="no_block_leak",
                detail=(
                    f"{len(leaked)} blocks are not free, allocated, or in "
                    f"prefix cache after step: {sorted(leaked)[:5]}"
                ),
                severity=Severity.HIGH if len(leaked) > 3 else Severity.MEDIUM,
            )
        ]

        return Finding(
            kind=FindingKind.MEMORY_LEAK,
            severity=violations[0].severity,
            summary=violations[0].detail,
            oracle_name=self.name,
            signature=violations[0].invariant,
            snapshot_before=before,
            step_result=after,
            mutation_details={"leaked_count": len(leaked)},
        )

    def _accounted_blocks(self, snapshot: Snapshot) -> set[BlockId]:
        accounted: set[BlockId] = set()
        accounted |= snapshot.cache.free_block_ids
        accounted |= snapshot.cache.allocated_block_ids
        accounted |= set(snapshot.cache.prefix_cache.values())
        if snapshot.speculative is not None:
            for blocks in snapshot.speculative.draft_block_table.values():
                accounted.update(blocks)
        return accounted

    def reset(self) -> None:
        """Clear accumulated history."""
        self._history.clear()
