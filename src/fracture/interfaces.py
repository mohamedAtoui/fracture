"""Core protocols (interfaces) for Fracture.

Every extensible piece of Fracture implements one of three protocols:
``Target``, ``Mutator``, or ``Oracle``. This is the entire contract surface.

Implementing a new inference engine adapter means implementing ``Target``.
Implementing a new mutation strategy means implementing ``Mutator``.
Implementing a new bug detector means implementing ``Oracle``.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Protocol, runtime_checkable

from fracture.types import Finding, Snapshot, StepResult, Violation


class WarmupConfig:
    """Configuration for warming up a target with realistic state."""

    def __init__(self, num_requests: int = 50, prompt_lengths: list[int] | None = None) -> None:
        self.num_requests = num_requests
        self.prompt_lengths = prompt_lengths or [64, 128, 256, 512, 1024]


@runtime_checkable
class Target(Protocol):
    """Protocol for inference engine adapters.

    A Target knows how to snapshot, restore, and step an inference engine.
    All engine-specific logic lives here. The rest of Fracture is engine-agnostic.

    Lifecycle::

        target = SomeTarget(...)
        target.warmup(config)       # build realistic internal state
        snap = target.snapshot()    # capture state
        target.restore(snap)        # restore to captured state
        result = target.step()      # run one scheduler step
        violations = target.check_invariants()  # check structural health
    """

    def warmup(self, config: WarmupConfig) -> None:
        """Populate the engine with realistic state by processing requests."""
        ...

    def snapshot(self) -> Snapshot:
        """Capture the engine's current internal state as an abstract Snapshot."""
        ...

    def restore(self, snapshot: Snapshot) -> None:
        """Restore the engine to a previously captured (or mutated) state."""
        ...

    def step(self) -> StepResult:
        """Execute one scheduler step and return the result."""
        ...

    def check_invariants(self) -> list[Violation]:
        """Check engine-specific structural invariants.

        Returns an empty list if all invariants hold.
        """
        ...


@runtime_checkable
class Mutator(Protocol):
    """Protocol for snapshot mutation strategies.

    A Mutator takes a snapshot and returns a new, perturbed snapshot.
    Mutators must not modify the input snapshot in-place.
    """

    name: str

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        """Return a mutated copy of the snapshot.

        The original snapshot must not be modified. Use ``copy.deepcopy``
        or construct a new ``Snapshot`` from scratch.

        Args:
            snapshot: The snapshot to mutate. Do not modify in place.
            rng: Seeded random source for reproducible mutations.

        Returns:
            A new ``Snapshot`` with the mutation applied.
        """
        ...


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
class ComposeMutator:
    """Apply multiple mutators in sequence.

    Each mutator receives the output of the previous one, creating
    a pipeline of mutations applied to a single snapshot.

    Example::

        mutator = ComposeMutator([
            BlockSwapMutator(),
            PrefixCorruptMutator(corruption_rate=0.1),
        ])
        mutated = mutator.mutate(snapshot, rng)
    """

    mutators: list[Mutator]
    name: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            names = [m.name for m in self.mutators]
            self.name = " + ".join(names)

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        result = snapshot
        for mutator in self.mutators:
            result = mutator.mutate(result, rng)
        return result


@dataclass
class CompositeOracle:
    """Check multiple oracles, returning the first finding.

    Oracles are checked in order. The first one that returns a ``Finding``
    wins. If all oracles return ``None``, the composite returns ``None``.

    Example::

        oracle = CompositeOracle([
            CrashOracle(),
            InvariantOracle(),
            OutputDivergenceOracle(tolerance=1e-6),
        ])
        finding = oracle.check(before, after)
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
