"""Fuzzing loop: the core snapshot-mutate-restore-step-check cycle."""

from __future__ import annotations

import copy
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from random import Random

from fracture.mutators.mutator import Mutator
from fracture.oracles.oracle import Finding, FindingKind, Oracle, StepResult
from fracture.targets.target import Target


@dataclass
class FuzzConfig:
    """Configuration for a fuzzing campaign."""

    iterations: int = 100
    seed: int = 42
    stop_on_first: bool = False
    validate_snapshots: bool = True
    save_findings: bool = True
    findings_dir: str = ".fracture/findings"


@dataclass
class CampaignStats:
    """Aggregate statistics from a fuzzing campaign."""

    iterations: int = 0
    findings: int = 0
    crashes: int = 0
    invariant_violations: int = 0
    output_divergences: int = 0
    elapsed_ms: float = 0.0

    def __str__(self) -> str:
        return (
            f"Campaign: {self.iterations} iterations, "
            f"{self.findings} findings "
            f"({self.crashes} crashes, "
            f"{self.invariant_violations} invariant violations, "
            f"{self.output_divergences} output divergences) "
            f"in {self.elapsed_ms:.0f}ms"
        )


def _make_finding_id() -> str:
    return uuid.uuid4().hex[:12]


def _deduplicate_key(finding: Finding) -> str:
    return f"{finding.kind.name}:{finding.mutator_name}:{finding.summary}"


class FuzzLoop:
    """The core fuzzing loop.

    Implements the snapshot -> mutate -> restore -> step -> check cycle.
    Yields findings as they are discovered.
    """

    def __init__(
        self,
        target: Target,
        mutator: Mutator,
        oracle: Oracle,
        config: FuzzConfig | None = None,
    ) -> None:
        self._target = target
        self._mutator = mutator
        self._oracle = oracle
        self._config = config or FuzzConfig()
        self._rng = Random(self._config.seed)
        self._seen: set[str] = set()
        self._stats = CampaignStats()

    @property
    def stats(self) -> CampaignStats:
        return self._stats

    def run(self) -> list[Finding]:
        """Run the full campaign and return all findings."""
        return list(self.iter_findings())

    def iter_findings(self) -> Iterator[Finding]:
        """Iterate through the campaign, yielding findings as discovered."""
        baseline = self._target.snapshot()
        start = time.monotonic()

        for i in range(self._config.iterations):
            self._stats.iterations = i + 1

            mutated = self._mutator.mutate(copy.deepcopy(baseline), self._rng)

            if self._config.validate_snapshots:
                mutated.validate()

            try:
                self._target.restore(mutated)
                result = self._target.step()
            except Exception as exc:
                result = StepResult(
                    crashed=True,
                    exception=exc,
                    duration_ms=(time.monotonic() - start) * 1000,
                )

            engine_violations = self._target.check_invariants()
            result.violations.extend(engine_violations)

            finding = self._oracle.check(mutated, result)
            if finding is not None:
                finding.id = _make_finding_id()
                finding.mutator_name = self._mutator.name
                key = _deduplicate_key(finding)
                if key not in self._seen:
                    self._seen.add(key)
                    self._update_stats(finding)
                    yield finding

                    if self._config.stop_on_first:
                        break

            try:
                self._target.restore(baseline)
            except Exception:
                baseline = self._target.snapshot()

        self._stats.elapsed_ms = (time.monotonic() - start) * 1000

    def _update_stats(self, finding: Finding) -> None:
        self._stats.findings += 1
        if finding.kind == FindingKind.CRASH:
            self._stats.crashes += 1
        elif finding.kind == FindingKind.INVARIANT_VIOLATION:
            self._stats.invariant_violations += 1
        elif finding.kind == FindingKind.OUTPUT_DIVERGENCE:
            self._stats.output_divergences += 1
