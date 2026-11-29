"""Fracture: Internal state snapshot fuzzing for LLM inference engines.

Fracture finds deep bugs in LLM serving systems by snapshotting their
internal state, mutating it, and checking what breaks.

Quick start::

    import fracture
    from fracture.targets.vllm import VLLMTarget

    campaign = fracture.Campaign(target=VLLMTarget(model="Qwen/Qwen2.5-0.5B-Instruct"))
    findings = campaign.run()

Full control::

    from fracture.mutators import BlockSwapMutator, ComposeMutator
    from fracture.oracles import CrashOracle, InvariantOracle

    target = VLLMTarget(model="Qwen/Qwen2.5-0.5B-Instruct")
    campaign = fracture.Campaign(
        target=target,
        mutator=ComposeMutator([BlockSwapMutator()]),
        oracles=[CrashOracle(), InvariantOracle()],
        iterations=1000,
    )
    findings = campaign.run()
"""

from __future__ import annotations

from dataclasses import dataclass

from fracture.loop import CampaignStats, FuzzConfig, FuzzLoop
from fracture.mutators import MutatorFactory
from fracture.mutators.mutator import ComposeMutator, Mutator
from fracture.oracles import OracleFactory
from fracture.oracles.oracle import (
    CompositeOracle,
    Finding,
    FindingId,
    FindingKind,
    Oracle,
    Reachability,
    Severity,
    StepResult,
    Violation,
)
from fracture.snapshot import (
    Block,
    CacheState,
    DistributedState,
    RequestState,
    SchedulerState,
    Snapshot,
    SpeculativeState,
    TransferChunk,
)
from fracture.targets.target import Target, WarmupConfig

__version__ = "0.1.0"

__all__ = [
    "Block",
    "CacheState",
    "Campaign",
    "CampaignStats",
    "ComposeMutator",
    "CompositeOracle",
    "DistributedState",
    "Finding",
    "FindingId",
    "FindingKind",
    "FuzzConfig",
    "FuzzLoop",
    "Mutator",
    "MutatorFactory",
    "Oracle",
    "OracleFactory",
    "Reachability",
    "RequestState",
    "SchedulerState",
    "Severity",
    "Snapshot",
    "SpeculativeState",
    "StepResult",
    "Target",
    "TransferChunk",
    "Violation",
    "WarmupConfig",
    "__version__",
]


@dataclass
class Campaign:
    """A configured fuzzing campaign ready to execute.

    This is the primary entry point for Fracture. It handles warmup,
    default mutator/oracle selection, and campaign execution.

    Example::

        import fracture
        from fracture.targets.vllm import VLLMTarget

        campaign = fracture.Campaign(
            target=VLLMTarget(model="Qwen/Qwen2.5-0.5B-Instruct"),
            iterations=500,
        )
        findings = campaign.run()
        for f in findings:
            print(f)
    """

    target: Target
    mutator: Mutator | None = None
    oracles: list[Oracle] | None = None
    iterations: int = 100
    seed: int = 42
    warmup: bool = True
    warmup_requests: int = 50
    stop_on_first: bool = False

    def run(self) -> list[Finding]:
        """Execute the campaign and return all findings."""
        if self.warmup:
            self.target.warmup(WarmupConfig(num_requests=self.warmup_requests))

        mutator = self.mutator or MutatorFactory.default()
        oracles = self.oracles or OracleFactory.default()

        config = FuzzConfig(
            iterations=self.iterations,
            seed=self.seed,
            stop_on_first=self.stop_on_first,
        )
        loop = FuzzLoop(self.target, mutator, oracles, config)
        return loop.run()
