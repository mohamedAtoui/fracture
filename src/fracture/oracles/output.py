"""Output divergence oracle: detects when mutation changes model output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeGuard

from fracture.oracles.oracle import Finding, FindingKind, Severity, StepResult
from fracture.snapshot import EngineSpecificValue, Snapshot


@dataclass
class OutputDivergenceOracle:
    """Detect output changes caused by state mutation.

    Compares the output tokens from a mutated run against expected tokens
    (stored in the snapshot or step result metadata). Any divergence beyond
    the tolerance threshold is reported as a finding.

    This oracle requires a baseline run to compare against. The baseline
    output tokens should be stored in ``before.engine_specific["baseline_output"]``
    by the target adapter.
    """

    name: str = "output_divergence"
    baseline_key: str = "baseline_output"

    @staticmethod
    def _is_token_batch(value: EngineSpecificValue | None) -> TypeGuard[list[list[int]]]:
        if not isinstance(value, list) or not value:
            return False
        return all(isinstance(row, list) for row in value)

    def check(self, before: Snapshot, after: StepResult) -> Finding | None:
        baseline = before.engine_specific.get(self.baseline_key)
        if not self._is_token_batch(baseline) or after.output_tokens is None:
            return None

        divergences: list[tuple[int, list[int], list[int]]] = []
        for i, (expected, actual) in enumerate(zip(baseline, after.output_tokens, strict=False)):
            if expected != actual:
                divergences.append((i, expected, actual))

        if not divergences:
            return None

        first_req, expected_tokens, actual_tokens = divergences[0]
        summary = (
            f"Output diverged for {len(divergences)} request(s). "
            f"First divergence at request index {first_req}: "
            f"expected {len(expected_tokens)} tokens, got {len(actual_tokens)}"
        )

        return Finding(
            kind=FindingKind.OUTPUT_DIVERGENCE,
            severity=Severity.HIGH,
            summary=summary,
            oracle_name=self.name,
            signature="output_divergence",
            snapshot_before=before,
            step_result=after,
            mutation_details={
                "divergent_requests": len(divergences),
                "first_divergent_index": first_req,
            },
        )
