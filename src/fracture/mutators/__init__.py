"""Built-in mutation strategies for Fracture.

All mutators operate on the engine-agnostic ``Snapshot`` type and can be
composed with ``ComposeMutator``.

Example::

    from fracture.mutators import BlockSwapMutator, PrefixCorruptMutator, ComposeMutator

    mutator = ComposeMutator([
        BlockSwapMutator(),
        PrefixCorruptMutator(corruption_rate=0.1),
    ])
"""

from fracture.interfaces import ComposeMutator
from fracture.mutators.block_table import BlockCorruptMutator, BlockSwapMutator
from fracture.mutators.prefix_cache import PrefixCorruptMutator, PrefixEvictMutator
from fracture.mutators.scheduler import RequestInjectMutator, SchedulerReorderMutator

__all__ = [
    "BlockCorruptMutator",
    "BlockSwapMutator",
    "ComposeMutator",
    "PrefixCorruptMutator",
    "PrefixEvictMutator",
    "RequestInjectMutator",
    "SchedulerReorderMutator",
    "default_mutator",
]


def default_mutator() -> ComposeMutator:
    """Return the standard mutator used when none is specified."""
    return ComposeMutator(
        [
            BlockSwapMutator(),
            PrefixCorruptMutator(),
            SchedulerReorderMutator(),
        ]
    )
