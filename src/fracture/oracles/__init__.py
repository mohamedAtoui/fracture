"""Built-in bug detection oracles for Fracture.

All oracles operate on the engine-agnostic ``Snapshot`` and ``StepResult``
types and can be composed with ``CompositeOracle``.

Example::

    from fracture.oracles import CrashOracle, InvariantOracle, CompositeOracle

    oracle = CompositeOracle([CrashOracle(), InvariantOracle()])
"""

from fracture.oracles.accounting import AccountingOracle
from fracture.oracles.crash import CrashOracle
from fracture.oracles.distributed import DistributedConsistencyOracle
from fracture.oracles.invariant import InvariantOracle
from fracture.oracles.memory_leak import MemoryLeakOracle
from fracture.oracles.oracle import CompositeOracle, Oracle
from fracture.oracles.output import OutputDivergenceOracle
from fracture.oracles.scheduling import SchedulingDivergenceOracle


class OracleFactory:
    """Factory for standard oracle configurations."""

    @staticmethod
    def default() -> list[Oracle]:
        """Return the standard oracle list used when none is specified."""
        return [CrashOracle(), InvariantOracle()]

    @staticmethod
    def all() -> list[Oracle]:
        """Return every built-in oracle for maximum coverage."""
        return [
            CrashOracle(),
            InvariantOracle(),
            OutputDivergenceOracle(),
            SchedulingDivergenceOracle(),
            AccountingOracle(),
            MemoryLeakOracle(),
        ]


__all__ = [
    "AccountingOracle",
    "CompositeOracle",
    "CrashOracle",
    "DistributedConsistencyOracle",
    "InvariantOracle",
    "MemoryLeakOracle",
    "OracleFactory",
    "OutputDivergenceOracle",
    "SchedulingDivergenceOracle",
]
