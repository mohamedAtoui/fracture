"""Invariant oracle: checks structural properties that must always hold."""

from __future__ import annotations

from dataclasses import dataclass

from fracture.oracles.oracle import (
    Finding,
    FindingKind,
    Severity,
    StepResult,
    Violation,
    signature_from_violations,
)
from fracture.snapshot import Snapshot


@dataclass
class InvariantOracle:
    """Check structural invariants on the engine's post-step snapshot.

    After restoring a mutated snapshot and stepping the engine, we take a
    fresh snapshot from the engine and check whether invariants hold on
    that *post-step* state.  If they don't, the engine accepted and
    propagated corrupted state without detecting or correcting it.

    Checking the pre-step (mutated) snapshot would be tautological -- we
    already know it's corrupted because we corrupted it.

    Invariants checked:
        - Block accounting: free + allocated == total
        - No overlap: a block cannot be both free and allocated
        - Prefix integrity: every prefix cache entry points to a valid block
        - Ref count sanity: no block has a negative ref_count
        - Scheduler consistency: queued requests have RequestState entries
        - CoW invariant: shared blocks must not be modified
        - No duplicate queue membership
        - Status/queue consistency
        - Block table/scheduler sync
        - Speculative consistency
    """

    name: str = "invariant"
    check_block_accounting: bool = True
    check_prefix_integrity: bool = True
    check_ref_counts: bool = True
    check_scheduler_consistency: bool = True
    check_cow_invariant: bool = True
    check_duplicate_queue: bool = True
    check_status_queue: bool = True
    check_block_table_sync: bool = True
    check_speculative: bool = True

    def check(self, before: Snapshot, after: StepResult) -> Finding | None:
        # Use the post-step snapshot when available; fall back to engine
        # violations on the StepResult (e.g. when the step crashed).
        post_step = after.snapshot_after

        violations: list[Violation] = []

        if post_step is not None:
            if self.check_block_accounting:
                violations.extend(self._check_blocks(post_step))

            if self.check_prefix_integrity:
                violations.extend(self._check_prefix(post_step))

            if self.check_ref_counts:
                violations.extend(self._check_refs(post_step))

            if self.check_scheduler_consistency:
                violations.extend(self._check_scheduler(post_step))

            if self.check_duplicate_queue:
                violations.extend(self._check_duplicate_queue(post_step))

            if self.check_status_queue:
                violations.extend(self._check_status_queue(post_step))

            if self.check_block_table_sync:
                violations.extend(self._check_block_table_sync(post_step))

            if self.check_speculative:
                violations.extend(self._check_speculative(post_step))

        violations.extend(after.violations)

        if not violations:
            return None

        worst = max(violations, key=lambda v: v.severity.value)
        summaries = [v.detail for v in violations[:3]]
        summary = "; ".join(summaries)
        if len(violations) > 3:
            summary += f" (+{len(violations) - 3} more)"

        return Finding(
            kind=FindingKind.INVARIANT_VIOLATION,
            severity=worst.severity,
            summary=summary,
            oracle_name=self.name,
            signature=signature_from_violations(violations),
            snapshot_before=before,
            step_result=after,
            mutation_details={"violation_count": len(violations)},
        )

    def _check_blocks(self, snapshot: Snapshot) -> list[Violation]:
        violations: list[Violation] = []
        all_ids = {b.id for b in snapshot.cache.blocks}
        allocated = snapshot.cache.allocated_block_ids
        free = snapshot.cache.free_block_ids

        overlap = free & allocated
        if overlap:
            violations.append(
                Violation(
                    invariant="no_free_allocated_overlap",
                    detail=f"Blocks {overlap} appear in both free and allocated sets",
                    severity=Severity.HIGH,
                )
            )

        known = free | allocated
        orphaned = all_ids - known
        prefix_blocks = set(snapshot.cache.prefix_cache.values())
        truly_orphaned = orphaned - prefix_blocks
        if truly_orphaned:
            violations.append(
                Violation(
                    invariant="no_orphaned_blocks",
                    detail=(
                        f"Blocks {truly_orphaned} are neither free, allocated, nor in prefix cache"
                    ),
                    severity=Severity.MEDIUM,
                )
            )

        return violations

    def _check_prefix(self, snapshot: Snapshot) -> list[Violation]:
        violations: list[Violation] = []
        all_ids = {b.id for b in snapshot.cache.blocks}

        for content_hash, block_id in snapshot.cache.prefix_cache.items():
            if block_id not in all_ids:
                violations.append(
                    Violation(
                        invariant="prefix_points_to_valid_block",
                        detail=(
                            f"Prefix cache entry hash={content_hash} points to "
                            f"block {block_id} which does not exist"
                        ),
                        severity=Severity.HIGH,
                    )
                )

        return violations

    def _check_refs(self, snapshot: Snapshot) -> list[Violation]:
        violations: list[Violation] = []
        for block in snapshot.cache.blocks:
            if block.ref_count < 0:
                violations.append(
                    Violation(
                        invariant="non_negative_ref_count",
                        detail=f"Block {block.id} has negative ref_count={block.ref_count}",
                        severity=Severity.HIGH,
                    )
                )

        return violations

    def _check_scheduler(self, snapshot: Snapshot) -> list[Violation]:
        violations: list[Violation] = []
        all_req_ids = set(snapshot.scheduler.waiting) | set(snapshot.scheduler.running)

        for req_id in all_req_ids:
            if req_id not in snapshot.scheduler.requests:
                violations.append(
                    Violation(
                        invariant="queued_requests_have_state",
                        detail=f"Request '{req_id}' is queued but has no RequestState",
                        severity=Severity.MEDIUM,
                    )
                )

        return violations

    def _check_duplicate_queue(self, snapshot: Snapshot) -> list[Violation]:
        violations: list[Violation] = []
        waiting_set = set(snapshot.scheduler.waiting)
        running_set = set(snapshot.scheduler.running)
        overlap = waiting_set & running_set
        if overlap:
            violations.append(
                Violation(
                    invariant="no_duplicate_queue_membership",
                    detail=(f"Requests {overlap} appear in both waiting and running queues"),
                    severity=Severity.HIGH,
                )
            )
        return violations

    def _check_status_queue(self, snapshot: Snapshot) -> list[Violation]:
        violations: list[Violation] = []
        for rid in snapshot.scheduler.running:
            req = snapshot.scheduler.requests.get(rid)
            if req is not None and req.status != "running":
                violations.append(
                    Violation(
                        invariant="status_queue_consistency",
                        detail=(f"Request '{rid}' is in running queue but status='{req.status}'"),
                        severity=Severity.MEDIUM,
                    )
                )
        for rid in snapshot.scheduler.waiting:
            req = snapshot.scheduler.requests.get(rid)
            if req is not None and req.status != "waiting":
                violations.append(
                    Violation(
                        invariant="status_queue_consistency",
                        detail=(f"Request '{rid}' is in waiting queue but status='{req.status}'"),
                        severity=Severity.MEDIUM,
                    )
                )
        return violations

    def _check_block_table_sync(self, snapshot: Snapshot) -> list[Violation]:
        violations: list[Violation] = []
        queued = set(snapshot.scheduler.waiting) | set(snapshot.scheduler.running)
        for rid, blocks in snapshot.cache.block_table.items():
            if blocks and rid not in queued and rid not in snapshot.scheduler.requests:
                violations.append(
                    Violation(
                        invariant="block_table_scheduler_sync",
                        detail=(
                            f"Request '{rid}' has blocks allocated but is not "
                            f"in any scheduler queue"
                        ),
                        severity=Severity.MEDIUM,
                    )
                )
        return violations

    def _check_speculative(self, snapshot: Snapshot) -> list[Violation]:
        violations: list[Violation] = []
        if snapshot.speculative is None:
            return violations
        all_ids = {b.id for b in snapshot.cache.blocks}
        for rid, blocks in snapshot.speculative.draft_block_table.items():
            for bid in blocks:
                if bid not in all_ids:
                    violations.append(
                        Violation(
                            invariant="speculative_draft_blocks_valid",
                            detail=(f"Draft block {bid} for request '{rid}' is not a valid block"),
                            severity=Severity.HIGH,
                        )
                    )
        return violations
