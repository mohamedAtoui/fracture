"""Cache domain mutators -- block table, block lifecycle, and prefix cache."""

from fracture.mutators.cache.block_lifecycle import (
    CowViolationMutator,
    CrossContaminationMutator,
    DoubleAllocMutator,
    PoolExhaustionMutator,
    RefCountLeakMutator,
    RefCountUnderflowMutator,
    StaleBlockMutator,
)
from fracture.mutators.cache.block_table import (
    BlockBoundaryCorruptMutator,
    BlockCorruptMutator,
    BlockSwapMutator,
    BlockTableAliasMutator,
    BlockTableTruncationMutator,
    CorruptionSource,
)
from fracture.mutators.cache.prefix_cache import (
    IntraStepReuseMutator,
    PartialPrefixEvictMutator,
    PhantomPrefixMutator,
    PrefixCorruptMutator,
    PrefixEvictMutator,
    PrefixNamespaceCollisionMutator,
    UnboundedPrefixGrowthMutator,
)

__all__ = [
    "BlockBoundaryCorruptMutator",
    "BlockCorruptMutator",
    "BlockSwapMutator",
    "BlockTableAliasMutator",
    "BlockTableTruncationMutator",
    "CorruptionSource",
    "CowViolationMutator",
    "CrossContaminationMutator",
    "DoubleAllocMutator",
    "IntraStepReuseMutator",
    "PartialPrefixEvictMutator",
    "PhantomPrefixMutator",
    "PoolExhaustionMutator",
    "PrefixCorruptMutator",
    "PrefixEvictMutator",
    "PrefixNamespaceCollisionMutator",
    "RefCountLeakMutator",
    "RefCountUnderflowMutator",
    "StaleBlockMutator",
    "UnboundedPrefixGrowthMutator",
]
