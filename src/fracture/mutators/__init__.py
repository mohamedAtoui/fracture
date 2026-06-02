"""Built-in snapshot mutation strategies for Fracture.

All mutators operate on the engine-agnostic ``Snapshot`` type and can
be composed with ``ComposeMutator``.

Example::

    from fracture.mutators import BlockSwapMutator, ComposeMutator

    mutator = ComposeMutator([BlockSwapMutator(), PrefixCorruptMutator()])
"""

from fracture.mutators.cache import (
    BlockBoundaryCorruptMutator,
    BlockCorruptMutator,
    BlockSwapMutator,
    BlockTableAliasMutator,
    BlockTableTruncationMutator,
    CorruptionSource,
    CowViolationMutator,
    CrossContaminationMutator,
    DoubleAllocMutator,
    IntraStepReuseMutator,
    PartialPrefixEvictMutator,
    PhantomPrefixMutator,
    PoolExhaustionMutator,
    PrefixCorruptMutator,
    PrefixEvictMutator,
    PrefixNamespaceCollisionMutator,
    RefCountLeakMutator,
    RefCountUnderflowMutator,
    StaleBlockMutator,
    UnboundedPrefixGrowthMutator,
)
from fracture.mutators.distributed import (
    ChunkPlanMismatchMutator,
    RankCacheDivergenceMutator,
    SchedulerHangMutator,
    SharedMemoryRaceMutator,
    StagingRingLeakMutator,
    TransferCorruptionMutator,
)
from fracture.mutators.mutator import ComposeMutator
from fracture.mutators.scheduler import (
    ChunkBoundaryShiftMutator,
    CompletionWithoutCleanupMutator,
    DuplicateRequestMutator,
    InjectTarget,
    PreemptionAccountingMutator,
    PriorityInversionMutator,
    RequestInjectMutator,
    RunningExceedsCapacityMutator,
    SchedulerReorderMutator,
    StatusMismatchMutator,
    TokenCountCorruptionMutator,
)
from fracture.mutators.speculative import (
    BonusTokenMismatchMutator,
    DraftCacheDivergenceMutator,
    PositionDesyncMutator,
    QuantNoiseAcceptanceMutator,
    RaggedAcceptanceMutator,
)


class MutatorFactory:
    """Factory for standard mutator configurations."""

    @staticmethod
    def default() -> ComposeMutator:
        """Return the standard mutator used when none is specified."""
        return ComposeMutator(
            [
                BlockSwapMutator(),
                BlockCorruptMutator(),
                PrefixCorruptMutator(),
                SchedulerReorderMutator(),
            ]
        )


__all__ = [
    "BlockBoundaryCorruptMutator",
    "BlockCorruptMutator",
    "BlockSwapMutator",
    "BlockTableAliasMutator",
    "BlockTableTruncationMutator",
    "BonusTokenMismatchMutator",
    "ChunkBoundaryShiftMutator",
    "ChunkPlanMismatchMutator",
    "CompletionWithoutCleanupMutator",
    "ComposeMutator",
    "CorruptionSource",
    "CowViolationMutator",
    "CrossContaminationMutator",
    "DoubleAllocMutator",
    "DraftCacheDivergenceMutator",
    "DuplicateRequestMutator",
    "InjectTarget",
    "IntraStepReuseMutator",
    "MutatorFactory",
    "PartialPrefixEvictMutator",
    "PhantomPrefixMutator",
    "PoolExhaustionMutator",
    "PositionDesyncMutator",
    "PreemptionAccountingMutator",
    "PrefixCorruptMutator",
    "PrefixEvictMutator",
    "PrefixNamespaceCollisionMutator",
    "PriorityInversionMutator",
    "QuantNoiseAcceptanceMutator",
    "RaggedAcceptanceMutator",
    "RankCacheDivergenceMutator",
    "RefCountLeakMutator",
    "RefCountUnderflowMutator",
    "RequestInjectMutator",
    "RunningExceedsCapacityMutator",
    "SchedulerHangMutator",
    "SchedulerReorderMutator",
    "SharedMemoryRaceMutator",
    "StagingRingLeakMutator",
    "StaleBlockMutator",
    "StatusMismatchMutator",
    "TokenCountCorruptionMutator",
    "TransferCorruptionMutator",
    "UnboundedPrefixGrowthMutator",
]
