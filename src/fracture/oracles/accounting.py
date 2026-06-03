"""Accounting oracle: detects position, token count, and cache accounting drift."""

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
        violations.extend(self._check_accounting_drift(before, post_step))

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
            signature=signature_from_violations(violations),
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

    def _check_accounting_drift(self, clean: Snapshot, post_step: Snapshot) -> list[Violation]:
        """Detect when corrupted accounting fields persist after a step.

        Compares the clean (pre-mutation) snapshot against the post-step
        snapshot.  If ``num_cached_tokens`` or ``num_preemptions`` changed
        and the engine preserved the corruption, it indicates the engine
        has no self-correction for accounting fields.

        Checks all requests present in both snapshots (running and
        waiting), because corrupted running requests may be preempted
        to waiting during ``schedule()``.
        """
        violations: list[Violation] = []
        post_all_rids = set(post_step.scheduler.running) | set(post_step.scheduler.waiting)
        for rid in post_all_rids:
            post_req = post_step.scheduler.requests.get(rid)
            clean_req = clean.scheduler.requests.get(rid)
            if post_req is None or clean_req is None:
                continue
            if post_req.num_cached_tokens != clean_req.num_cached_tokens:
                violations.append(
                    Violation(
                        invariant="cached_tokens_drift",
                        detail=(
                            f"Request '{rid}' num_cached_tokens drifted from "
                            f"{clean_req.num_cached_tokens} to {post_req.num_cached_tokens}"
                        ),
                        severity=Severity.HIGH,
                    )
                )
            if post_req.num_preemptions != clean_req.num_preemptions:
                violations.append(
                    Violation(
                        invariant="preemption_count_drift",
                        detail=(
                            f"Request '{rid}' num_preemptions drifted from "
                            f"{clean_req.num_preemptions} to {post_req.num_preemptions}"
                        ),
                        severity=Severity.MEDIUM,
                    )
                )
        return violations
