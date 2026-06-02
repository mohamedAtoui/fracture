"""Accounting oracle: detects position, token count, and cache accounting drift."""

from __future__ import annotations

from dataclasses import dataclass

from fracture.oracles.oracle import (
    Finding,
    FindingKind,
    Severity,
    StepResult,
    Violation,
)
from fracture.snapshot import Snapshot


@dataclass
class AccountingOracle:
    """Check that cached token counts, generated lengths, position IDs, and
    block counts are internally consistent after a step.

    Uses the post-step snapshot (``after.snapshot_after``) to check the
    engine's actual state after processing the corrupted input.  Checking
    the pre-step mutated snapshot would be tautological.

    Detects preemption accounting bugs, position drift, and token count
    corruption that silently produce garbage output without crashing.
    """

    name: str = "accounting"

    def check(self, before: Snapshot, after: StepResult) -> Finding | None:
        post_step = after.snapshot_after
        if post_step is None:
            return None

        violations: list[Violation] = []

        violations.extend(self._check_cached_tokens(post_step))
        violations.extend(self._check_position_ids(post_step))
        violations.extend(self._check_generated_len(post_step))

        if not violations:
            return None

        worst = max(violations, key=lambda v: v.severity.value)
        summaries = [v.detail for v in violations[:3]]
        summary = "; ".join(summaries)
        if len(violations) > 3:
            summary += f" (+{len(violations) - 3} more)"

        return Finding(
            kind=FindingKind.ACCOUNTING_MISMATCH,
            severity=worst.severity,
            summary=summary,
            oracle_name=self.name,
            snapshot_before=before,
            step_result=after,
            mutation_details={"violation_count": len(violations)},
        )

    def _check_cached_tokens(self, snapshot: Snapshot) -> list[Violation]:
        violations: list[Violation] = []
        for rid in snapshot.scheduler.running:
            req = snapshot.scheduler.requests.get(rid)
            if req is None:
                continue
            blocks = snapshot.cache.block_table.get(rid, [])
            total_tokens = req.prompt_len + req.generated_len
            if req.num_cached_tokens > total_tokens:
                violations.append(
                    Violation(
                        invariant="cached_tokens_within_bounds",
                        detail=(
                            f"Request '{rid}' claims {req.num_cached_tokens} cached "
                            f"tokens but only has {total_tokens} total tokens"
                        ),
                        severity=Severity.HIGH,
                    )
                )
            if req.num_cached_tokens > 0 and not blocks:
                violations.append(
                    Violation(
                        invariant="cached_tokens_have_blocks",
                        detail=(
                            f"Request '{rid}' claims {req.num_cached_tokens} cached "
                            f"tokens but has no blocks allocated"
                        ),
                        severity=Severity.HIGH,
                    )
                )
        return violations

    def _check_position_ids(self, snapshot: Snapshot) -> list[Violation]:
        violations: list[Violation] = []
        for rid in snapshot.scheduler.running:
            req = snapshot.scheduler.requests.get(rid)
            if req is None:
                continue
            expected_pos = req.prompt_len + req.generated_len
            if req.position_id > expected_pos:
                violations.append(
                    Violation(
                        invariant="position_id_within_bounds",
                        detail=(
                            f"Request '{rid}' has position_id={req.position_id} "
                            f"but expected at most {expected_pos}"
                        ),
                        severity=Severity.MEDIUM,
                    )
                )
        return violations

    def _check_generated_len(self, snapshot: Snapshot) -> list[Violation]:
        violations: list[Violation] = []
        for rid in snapshot.scheduler.running:
            req = snapshot.scheduler.requests.get(rid)
            if req is None:
                continue
            if req.generated_len < 0:
                violations.append(
                    Violation(
                        invariant="non_negative_generated_len",
                        detail=(f"Request '{rid}' has negative generated_len={req.generated_len}"),
                        severity=Severity.HIGH,
                    )
                )
        return violations
