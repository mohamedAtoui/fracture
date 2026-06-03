"""Scheduling divergence oracle: detects when mutation changes scheduling decisions."""

from __future__ import annotations

from dataclasses import dataclass

from fracture.oracles.oracle import Finding, FindingKind, Severity, StepResult
from fracture.snapshot import Snapshot


@dataclass
class SchedulingDivergenceOracle:
    """Detect scheduling decisions that diverge from a clean baseline.

    Compares the total number of scheduled tokens and request count from
    a step on corrupted state against the baseline captured during warmup.
    Divergence indicates that corrupted internal state (block tables,
    scheduler queues, accounting fields) is altering what the engine
    computes, which in practice causes wrong output for affected requests.

    The baseline is stored in ``before.engine_specific["baseline_scheduled_tokens"]``
    and ``before.engine_specific["baseline_scheduled_count"]`` by the target
    adapter during warmup.  Post-step scheduling decisions are stored in
    ``after.metadata["scheduled_tokens"]`` and ``after.metadata["scheduled_count"]``
    by the target adapter's ``step()`` method.
    """

    name: str = "scheduling_divergence"
    token_drop_threshold: float = 0.5

    def check(self, before: Snapshot, after: StepResult) -> Finding | None:
        if after.crashed:
            return None

        baseline_tokens = before.engine_specific.get("baseline_scheduled_tokens")
        baseline_count = before.engine_specific.get("baseline_scheduled_count")
        if not isinstance(baseline_tokens, int) or not isinstance(baseline_count, int):
            return None

        actual_tokens = after.metadata.get("scheduled_tokens")
        actual_count = after.metadata.get("scheduled_count")
        preempted = after.metadata.get("preempted_count", 0)
        if not isinstance(actual_tokens, int) or not isinstance(actual_count, int):
            return None

        divergences: list[str] = []
        # Stable category tags, decoupled from the variable counts in the
        # human-readable summary, so findings deduplicate by divergence kind.
        tags: list[str] = []

        # Detect significant token drop (corruption caused fewer tokens to be scheduled)
        if baseline_tokens > 0:
            ratio = actual_tokens / baseline_tokens
            if ratio < self.token_drop_threshold:
                divergences.append(
                    f"scheduled tokens dropped from {baseline_tokens} to "
                    f"{actual_tokens} ({ratio:.0%} of baseline)"
                )
                tags.append("token_drop")

        # Detect request count changes (requests dropped or duplicated)
        if actual_count < baseline_count:
            divergences.append(
                f"scheduled request count dropped from {baseline_count} to {actual_count}"
            )
            tags.append("count_drop")
        elif actual_count > baseline_count:
            divergences.append(
                f"scheduled request count grew from {baseline_count} to {actual_count}"
            )
            tags.append("count_grow")

        # Detect unexpected preemptions caused by corruption
        if isinstance(preempted, int) and preempted > 0:
            divergences.append(f"{preempted} request(s) preempted due to corrupted state")
            tags.append("preempt")

        if not divergences:
            return None

        summary = "; ".join(divergences)
        severity = Severity.HIGH if len(divergences) > 1 else Severity.MEDIUM

        return Finding(
            kind=FindingKind.OUTPUT_DIVERGENCE,
            severity=severity,
            summary=summary,
            oracle_name=self.name,
            signature=",".join(sorted(tags)),
            snapshot_before=before,
            step_result=after,
            mutation_details={
                "baseline_tokens": baseline_tokens,
                "actual_tokens": actual_tokens if isinstance(actual_tokens, int) else 0,
                "baseline_count": baseline_count,
                "actual_count": actual_count if isinstance(actual_count, int) else 0,
            },
        )
