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
from fracture.oracles.oracle import CompositeOracle
from fracture.oracles.output import OutputDivergenceOracle

__all__ = [
    "AccountingOracle",
    "CompositeOracle",
    "CrashOracle",
    "DistributedConsistencyOracle",
    "InvariantOracle",
    "MemoryLeakOracle",
    "OutputDivergenceOracle",
    "default_oracle",
]


def default_oracle() -> CompositeOracle:
    """Return the standard oracle used when none is specified."""
    return CompositeOracle(
        [
            CrashOracle(),
            InvariantOracle(),
        ]
    )
