"""Oracle protocol and finding types.

Defines the Oracle protocol (how to detect bugs), the CompositeOracle
composer, and all types that describe oracle output: Finding, Violation,
StepResult, Severity, FindingKind.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from enum import Enum, StrEnum, auto
from pathlib import Path
from typing import Protocol, runtime_checkable

from fracture.snapshot import Metadata, Snapshot


class Severity(Enum):
    LOW = auto()
    MEDIUM = auto()
    HIGH = auto()
    CRITICAL = auto()


class FindingKind(Enum):
    CRASH = auto()
    INVARIANT_VIOLATION = auto()
    OUTPUT_DIVERGENCE = auto()
    HANG = auto()
    MEMORY_LEAK = auto()
    ACCOUNTING_MISMATCH = auto()
    STATE_DESYNC = auto()


@dataclass
class Violation:
    """A single invariant violation detected by an oracle."""

    invariant: str
    detail: str
    severity: Severity = Severity.MEDIUM


@dataclass
class StepResult:
    """The result of executing a single engine step after restoring a snapshot."""

    crashed: bool = False
    exception: BaseException | None = None
    output_tokens: list[list[int]] | None = None
    violations: list[Violation] = field(default_factory=list)
    duration_ms: float = 0.0
    metadata: Metadata = field(default_factory=dict)
    snapshot_after: Snapshot | None = None

    @property
    def invariant_violated(self) -> bool:
        return len(self.violations) > 0


@dataclass(frozen=True)
class FindingId:
    """Unique identifier for a fuzzing finding.

    Owns ID generation and deduplication key construction.
    """

    value: str

    @classmethod
    def generate(cls) -> FindingId:
        """Create a new random finding ID."""
        return cls(value=uuid.uuid4().hex[:12])

    @staticmethod
    def deduplicate_key(finding: Finding) -> str:
        """Build a key for deduplicating findings by kind + mutator + summary."""
        return f"{finding.kind.name}:{finding.mutator_name}:{finding.summary}"


class Reachability(StrEnum):
    """Evidence for reaching a finding through public engine operations."""

    ARBITRARY_STATE = "arbitrary_internal_state"
    API_REPRODUCED = "api_reproduced"
    UNKNOWN = "unknown"


@dataclass
class Finding:
    """An oracle observation, requiring engine validation and reachability triage.

    Summary files alone are not replay bundles. Retain engine revision, initial
    and mutated snapshots, request history, and a replay command separately.
    """

    kind: FindingKind
    severity: Severity
    summary: str
    oracle_name: str
    mutator_name: str = ""
    id: str = ""
    snapshot_before: Snapshot | None = None
    step_result: StepResult | None = None
    mutation_details: Metadata = field(default_factory=dict)
    timestamp: float = field(default_factory=__import__("time").time)
    reachability: Reachability = Reachability.ARBITRARY_STATE

    def __str__(self) -> str:
        severity_str = self.severity.name
        kind_str = self.kind.name.replace("_", " ")
        lines = [
            f"{kind_str} ({severity_str})",
            f"  {self.summary}",
            "",
            f"  Mutator: {self.mutator_name}",
            f"  Oracle:  {self.oracle_name}",
            f"  Reachability: {self.reachability.value}",
        ]
        if self.mutation_details:
            details = ", ".join(f"{k}={v}" for k, v in self.mutation_details.items())
            lines.append(f"  Details: {details}")
        lines.append(f"  Finding: {self.id}")
        return "\n".join(lines)

    def save(self, directory: Path) -> Path:
        """Save finding to a JSON file for later reproduction."""
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.id}.json"
        data = {
            "id": self.id,
            "kind": self.kind.name,
            "severity": self.severity.name,
            "summary": self.summary,
            "mutator_name": self.mutator_name,
            "oracle_name": self.oracle_name,
            "mutation_details": self.mutation_details,
            "timestamp": self.timestamp,
            "reachability": self.reachability.value,
        }
        path.write_text(json.dumps(data, indent=2))
        return path


@runtime_checkable
class Oracle(Protocol):
    """Protocol for bug detection strategies.

    An Oracle examines the state before and after a step and decides
    whether a bug has been found.
    """

    name: str

    def check(self, before: Snapshot, after: StepResult) -> Finding | None:
        """Check for a bug.

        Args:
            before: The (mutated) snapshot that was restored before stepping.
            after: The result of stepping the engine from that state.

        Returns:
            A ``Finding`` if a bug was detected, or ``None`` if clean.
        """
        ...


@dataclass
class CompositeOracle:
    """Check multiple oracles, returning the first finding.

    Oracles are checked in order. The first one that returns a ``Finding``
    wins. If all oracles return ``None``, the composite returns ``None``.
    """

    oracles: list[Oracle]
    name: str = ""
    collect_all: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            names = [o.name for o in self.oracles]
            self.name = " | ".join(names)

    def check(self, before: Snapshot, after: StepResult) -> Finding | None:
        if self.collect_all:
            return self._check_all(before, after)
        for oracle in self.oracles:
            finding = oracle.check(before, after)
            if finding is not None:
                return finding
        return None

    def check_all(self, before: Snapshot, after: StepResult) -> list[Finding]:
        """Check all oracles and return every finding (not just the first)."""
        findings: list[Finding] = []
        for oracle in self.oracles:
            finding = oracle.check(before, after)
            if finding is not None:
                findings.append(finding)
        return findings

    def _check_all(self, before: Snapshot, after: StepResult) -> Finding | None:
        findings = self.check_all(before, after)
        return findings[0] if findings else None
