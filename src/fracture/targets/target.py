"""Target protocol and warmup configuration.

Defines the Target protocol -- the contract that every inference engine
adapter must satisfy -- and the WarmupConfig used to populate an engine
with realistic state before fuzzing.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from fracture.oracles.oracle import StepResult, Violation
from fracture.snapshot import Snapshot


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
        target.warmup(config)
        snap = target.snapshot()
        target.restore(snap)
        result = target.step()
        violations = target.check_invariants()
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
