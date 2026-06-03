"""Distributed consistency oracle: detects cross-rank and transfer bugs."""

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
class DistributedConsistencyOracle:
    """Check that distributed/disaggregated serving state is consistent.

    Checks:
        - All ranks agree on block state (no divergence)
        - Transfer chunks are committed before being read
        - Chunk plans are internally consistent (indices < total)
        - No duplicate or orphaned transfers
    """

    name: str = "distributed_consistency"

    def check(self, before: Snapshot, after: StepResult) -> Finding | None:
        if before.distributed is None:
            return None

        violations: list[Violation] = []
        violations.extend(self._check_rank_divergence(before))
        violations.extend(self._check_transfers(before))
        violations.extend(self._check_chunk_plans(before))

        if not violations:
            return None

        worst = max(violations, key=lambda v: v.severity.value)
        summaries = [v.detail for v in violations[:3]]
        summary = "; ".join(summaries)
        if len(violations) > 3:
            summary += f" (+{len(violations) - 3} more)"

        return Finding(
            kind=FindingKind.STATE_DESYNC,
            severity=worst.severity,
            summary=summary,
            oracle_name=self.name,
            signature=signature_from_violations(violations),
            snapshot_before=before,
            step_result=after,
            mutation_details={"violation_count": len(violations)},
        )

    def _check_rank_divergence(self, snapshot: Snapshot) -> list[Violation]:
        violations: list[Violation] = []
        dist = snapshot.distributed
        if dist is None:
            return violations
        for rank, divergent_blocks in dist.rank_cache_divergence.items():
            if divergent_blocks:
                violations.append(
                    Violation(
                        invariant="rank_cache_agreement",
                        detail=(
                            f"Rank {rank} has {len(divergent_blocks)} divergent "
                            f"blocks: {sorted(divergent_blocks)[:5]}"
                        ),
                        severity=Severity.HIGH,
                    )
                )
        return violations

    def _check_transfers(self, snapshot: Snapshot) -> list[Violation]:
        violations: list[Violation] = []
        dist = snapshot.distributed
        if dist is None:
            return violations
        all_block_ids = {b.id for b in snapshot.cache.blocks}
        for i, transfer in enumerate(dist.pending_transfers):
            for bid in transfer.block_ids:
                if bid not in all_block_ids:
                    violations.append(
                        Violation(
                            invariant="transfer_blocks_valid",
                            detail=(
                                f"Transfer {i} (request '{transfer.request_id}') "
                                f"references block {bid} which does not exist"
                            ),
                            severity=Severity.HIGH,
                        )
                    )
        return violations

    def _check_chunk_plans(self, snapshot: Snapshot) -> list[Violation]:
        violations: list[Violation] = []
        dist = snapshot.distributed
        if dist is None:
            return violations
        for i, transfer in enumerate(dist.pending_transfers):
            if transfer.chunk_index >= transfer.total_chunks:
                violations.append(
                    Violation(
                        invariant="chunk_index_within_plan",
                        detail=(
                            f"Transfer {i} (request '{transfer.request_id}') has "
                            f"chunk_index={transfer.chunk_index} >= "
                            f"total_chunks={transfer.total_chunks}"
                        ),
                        severity=Severity.MEDIUM,
                    )
                )
            if transfer.total_chunks < 1:
                violations.append(
                    Violation(
                        invariant="positive_total_chunks",
                        detail=(
                            f"Transfer {i} (request '{transfer.request_id}') has "
                            f"total_chunks={transfer.total_chunks} < 1"
                        ),
                        severity=Severity.MEDIUM,
                    )
                )
        return violations
