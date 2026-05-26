"""Mutator protocol and composition.

Defines the Mutator protocol (how to perturb a snapshot) and the
ComposeMutator composer that applies multiple mutators in sequence.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Protocol, runtime_checkable

from fracture.snapshot import Snapshot


@runtime_checkable
class Mutator(Protocol):
    """Protocol for snapshot mutation strategies.

    A Mutator receives an owned snapshot, mutates it in place, and returns it.
    The caller (``FuzzLoop``) is responsible for copying the baseline before
    handing it to a mutator -- mutators never copy.
    """

    name: str

    def mutate(self, snapshot: Snapshot, rng: Random) -> Snapshot:
        """Mutate the snapshot in place and return it.

        The caller guarantees that ``snapshot`` is a disposable copy.
        Mutators must not call ``copy.deepcopy`` internally.

        Args:
            snapshot: An owned snapshot to mutate in place.
            rng: Seeded random source for reproducible mutations.

        Returns:
            The same ``Snapshot`` instance, now mutated.
        """
        ...


@dataclass
class ComposeMutator:
    """Apply multiple mutators in sequence.

    Each mutator receives the output of the previous one, creating
    a pipeline of mutations applied to a single snapshot.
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
