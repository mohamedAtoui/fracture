"""Fracture: Internal state snapshot fuzzing for LLM inference engines.

Fracture finds deep bugs in LLM serving systems by snapshotting their
internal state, mutating it, and checking what breaks.

Quick start::

    import fracture
    from fracture.targets.vllm import VLLMTarget

    findings = fracture.fuzz(VLLMTarget(model="Qwen/Qwen2.5-0.5B-Instruct"))

Full control::

    from fracture.mutators import BlockSwapMutator, ComposeMutator
    from fracture.oracles import CrashOracle, InvariantOracle, CompositeOracle

    target = VLLMTarget(model="Qwen/Qwen2.5-0.5B-Instruct")
    findings = fracture.fuzz(
        target,
        mutator=ComposeMutator([BlockSwapMutator()]),
        oracle=CompositeOracle([CrashOracle(), InvariantOracle()]),
        iterations=1000,
    )
"""

from __future__ import annotations

from fracture.loop import CampaignStats, FuzzConfig, FuzzLoop
from fracture.mutators.mutator import ComposeMutator, Mutator
from fracture.oracles.oracle import (
    CompositeOracle,
    Finding,
    FindingKind,
    Oracle,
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
    "CampaignStats",
    "ComposeMutator",
    "CompositeOracle",
    "DistributedState",
    "Finding",
    "FindingKind",
    "FuzzConfig",
    "FuzzLoop",
    "Mutator",
    "Oracle",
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
    "fuzz",
]


def fuzz(
    target: Target,
    *,
    mutator: Mutator | None = None,
    oracle: Oracle | None = None,
    iterations: int = 100,
    seed: int = 42,
    warmup: bool = True,
    warmup_requests: int = 50,
    stop_on_first: bool = False,
) -> list[Finding]:
    """Run a fuzzing campaign against an inference engine target.

    This is the primary entry point for Fracture. It handles warmup,
    default mutator/oracle selection, and campaign execution.

    Args:
        target: The inference engine adapter to fuzz.
        mutator: Mutation strategy. Defaults to a standard set of mutators.
        oracle: Bug detection strategy. Defaults to crash + invariant checking.
        iterations: Number of mutate-step-check cycles to run.
        seed: Random seed for reproducible campaigns.
        warmup: Whether to warm up the target with synthetic requests first.
        warmup_requests: Number of warmup requests to send.
        stop_on_first: Stop the campaign after the first finding.

    Returns:
        List of ``Finding`` objects describing discovered bugs.

    Example::

        import fracture
        from fracture.targets.vllm import VLLMTarget

        findings = fracture.fuzz(
            VLLMTarget(model="Qwen/Qwen2.5-0.5B-Instruct"),
            iterations=500,
        )
        for f in findings:
            print(f)
    """
    if warmup:
        target.warmup(WarmupConfig(num_requests=warmup_requests))

    if mutator is None:
        from fracture.mutators import default_mutator

        mutator = default_mutator()

    if oracle is None:
        from fracture.oracles import default_oracle

        oracle = default_oracle()

    config = FuzzConfig(
        iterations=iterations,
        seed=seed,
        stop_on_first=stop_on_first,
    )
    loop = FuzzLoop(target, mutator, oracle, config)
    return loop.run()
