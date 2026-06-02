"""Run Fracture fuzzing experiments on Modal across GPUs and models.

Fans out a matrix of (model, GPU) combinations as parallel Modal functions,
collects findings and campaign stats, and writes a summary to a persistent
volume.  Models are paired to GPUs based on VRAM requirements rather than
testing every combination.

Usage::

    modal run experiments/modal_runner.py

The experiment matrix is defined by ``GPU_MODEL_MATRIX`` -- a mapping from
GPU spec strings to the list of models that fit comfortably in that GPU's
VRAM.
"""

from __future__ import annotations

import io
import json
import time
import traceback
from dataclasses import asdict, dataclass, field

import modal

# ---------------------------------------------------------------------------
# Image & app
# ---------------------------------------------------------------------------

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .env({"VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
    .pip_install_from_pyproject("pyproject.toml")
    .add_local_python_source("fracture")
)

app = modal.App("fracture-experiments", image=image)
volume = modal.Volume.from_name("fracture-results", create_if_missing=True)

VOLUME_MOUNT = "/results"

# ---------------------------------------------------------------------------
# Config & result types
# ---------------------------------------------------------------------------


@dataclass
class ExperimentConfig:
    """One cell in the experiment matrix."""

    model: str
    gpu: str
    iterations: int = 500
    seed: int = 42
    warmup_requests: int = 50
    gpu_memory_utilization: float = 0.90
    enforce_eager: bool = True
    max_model_len: int = 2048
    tensor_parallel_size: int = 1


@dataclass
class FindingSummary:
    """Serializable subset of a Finding for cross-process transfer."""

    kind: str
    severity: str
    summary: str
    oracle: str
    mutator: str


@dataclass
class ExperimentResult:
    """Output of a single experiment run."""

    config: ExperimentConfig
    iterations: int = 0
    findings_count: int = 0
    crashes: int = 0
    invariant_violations: int = 0
    output_divergences: int = 0
    accounting_mismatches: int = 0
    memory_leaks: int = 0
    elapsed_s: float = 0.0
    findings: list[FindingSummary] = field(default_factory=list)
    error: str | None = None

    def persist(self) -> None:
        """Write this result to the Modal volume from inside a container."""
        import os

        safe_model = self.config.model.replace("/", "_")
        fname = f"result_{self.config.gpu}_{safe_model}.json"
        path = os.path.join(VOLUME_MOUNT, fname)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


# ---------------------------------------------------------------------------
# Core experiment logic (runs inside Modal containers)
# ---------------------------------------------------------------------------


@dataclass
class ExperimentRunner:
    """Runs a single fuzzing campaign inside a GPU container."""

    config: ExperimentConfig

    def run(self) -> ExperimentResult:
        """Execute the campaign and return the result."""
        from fracture.loop import FuzzConfig, FuzzLoop
        from fracture.mutators import (
            BlockBoundaryCorruptMutator,
            BlockCorruptMutator,
            BlockSwapMutator,
            BlockTableAliasMutator,
            BlockTableTruncationMutator,
            ComposeMutator,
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
            SchedulerReorderMutator,
            StaleBlockMutator,
            UnboundedPrefixGrowthMutator,
        )
        from fracture.mutators.scheduler import (
            ChunkBoundaryShiftMutator,
            CompletionWithoutCleanupMutator,
            DuplicateRequestMutator,
            PreemptionAccountingMutator,
            PriorityInversionMutator,
            RunningExceedsCapacityMutator,
            StatusMismatchMutator,
            TokenCountCorruptionMutator,
        )
        from fracture.oracles import (
            AccountingOracle,
            CompositeOracle,
            CrashOracle,
            InvariantOracle,
            MemoryLeakOracle,
            OutputDivergenceOracle,
        )
        from fracture.targets.target import WarmupConfig
        from fracture.targets.vllm import VLLMTarget

        start = time.monotonic()
        config = self.config

        mutator = ComposeMutator(
            [
                # Cache: block table
                BlockSwapMutator(),
                BlockCorruptMutator(),
                BlockBoundaryCorruptMutator(),
                BlockTableAliasMutator(),
                BlockTableTruncationMutator(),
                CrossContaminationMutator(),
                StaleBlockMutator(),
                # Cache: block lifecycle
                CowViolationMutator(),
                DoubleAllocMutator(),
                IntraStepReuseMutator(),
                RefCountLeakMutator(),
                RefCountUnderflowMutator(),
                PoolExhaustionMutator(),
                # Cache: prefix cache
                PrefixCorruptMutator(),
                PrefixEvictMutator(),
                PartialPrefixEvictMutator(),
                PhantomPrefixMutator(),
                PrefixNamespaceCollisionMutator(),
                UnboundedPrefixGrowthMutator(),
                # Scheduler
                SchedulerReorderMutator(),
                ChunkBoundaryShiftMutator(),
                CompletionWithoutCleanupMutator(),
                DuplicateRequestMutator(),
                PreemptionAccountingMutator(),
                PriorityInversionMutator(),
                RunningExceedsCapacityMutator(),
                StatusMismatchMutator(),
                TokenCountCorruptionMutator(),
            ]
        )

        oracle = CompositeOracle(
            [
                CrashOracle(),
                InvariantOracle(),
                OutputDivergenceOracle(),
                AccountingOracle(),
                MemoryLeakOracle(),
            ]
        )

        try:
            target = VLLMTarget(
                model=config.model,
                tensor_parallel_size=config.tensor_parallel_size,
                gpu_memory_utilization=config.gpu_memory_utilization,
                enforce_eager=config.enforce_eager,
                max_model_len=config.max_model_len,
                seed=config.seed,
            )

            target.warmup(WarmupConfig(num_requests=config.warmup_requests))

            fuzz_config = FuzzConfig(
                iterations=config.iterations,
                seed=config.seed,
            )
            loop = FuzzLoop(target, mutator, oracle, fuzz_config)
            findings = loop.run()
            stats = loop.stats
            elapsed = time.monotonic() - start

            summaries = [
                FindingSummary(
                    kind=f.kind.name,
                    severity=f.severity.name,
                    summary=f.summary,
                    oracle=f.oracle_name,
                    mutator=f.mutator_name,
                )
                for f in findings
            ]

            result = ExperimentResult(
                config=config,
                iterations=stats.iterations,
                findings_count=stats.findings,
                crashes=stats.crashes,
                invariant_violations=stats.invariant_violations,
                output_divergences=stats.output_divergences,
                accounting_mismatches=stats.accounting_mismatches,
                memory_leaks=stats.memory_leaks,
                elapsed_s=elapsed,
                findings=summaries,
            )
        except Exception as exc:
            elapsed = time.monotonic() - start
            tb = traceback.format_exc()
            result = ExperimentResult(
                config=config,
                elapsed_s=elapsed,
                error=f"{type(exc).__name__}: {exc}\n{tb}",
            )

        result.persist()
        return result


# ---------------------------------------------------------------------------
# GPU → model matrix
#
# Each GPU is paired with models that fit comfortably in its VRAM.
# Approximate VRAM usage at fp16: ~2 GB per 1B params + KV cache overhead.
#
#   T4    (16 GB) → ≤ 4B dense
#   L4    (24 GB) → ≤ 8B dense
#   A10G  (24 GB) → ≤ 8B dense
#   L40S  (48 GB) → ≤ 14B dense
#   A100  (80 GB) → ≤ 27B dense
#   H100  (80 GB) → ≤ 27B dense
#   H200 (141 GB) → large MoE / 70B+
# ---------------------------------------------------------------------------

GPU_MODEL_MATRIX: dict[str, list[str]] = {
    # -- Entry-tier: tiny models (T4 = 16 GB) --
    "T4": [
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen3-1.7B",
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    ],
    # -- Mid-tier: small models (L4 = 24 GB, ~2-3 GB overhead) --
    "L4": [
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen3-4B",
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    ],
    # -- Mid-tier: small-to-medium models (A10G = 24 GB, more VRAM avail) --
    "A10G": [
        "Qwen/Qwen3-4B",
        "Qwen/Qwen3-8B",
        "microsoft/Phi-4-mini-instruct",
        "Qwen/Qwen3-1.7B",
    ],
    # -- High-tier: medium models (L40S = 48 GB) --
    "L40S": [
        "Qwen/Qwen3-8B",
        "Qwen/Qwen3-14B",
        "microsoft/Phi-4-mini-instruct",
        "Qwen/Qwen3-4B",
    ],
    # -- Top-tier: medium-large models (A100 = 80 GB, ~8-10 GB overhead) --
    "A100-80GB": [
        "Qwen/Qwen3-8B",
        "Qwen/Qwen3-14B",
        "microsoft/Phi-4-mini-instruct",
        "Qwen/Qwen3-4B",
    ],
    # -- Top-tier: large models (H100 = 80 GB) --
    "H100": [
        "Qwen/Qwen3-14B",
        "Qwen/Qwen3-32B",
        "Qwen/Qwen3-8B",
        "microsoft/Phi-4-mini-instruct",
    ],
    # -- Flagship: very large models (H200 = 141 GB) --
    "H200": [
        "Qwen/Qwen3-32B",
        "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
        "Qwen/Qwen3-14B",
    ],
}

# Flat lists derived from the matrix for summary output
ALL_GPUS: list[str] = list(GPU_MODEL_MATRIX.keys())
ALL_MODELS: list[str] = sorted({model for models in GPU_MODEL_MATRIX.values() for model in models})


# ---------------------------------------------------------------------------
# Per-GPU Modal functions (global scope, no serialized=True needed)
#
# Modal requires ``gpu`` at decoration time and functions in global scope.
# One function per GPU type; each delegates to ``ExperimentRunner.run()``.
# ---------------------------------------------------------------------------


@app.function(gpu="T4", timeout=3600, volumes={VOLUME_MOUNT: volume}, single_use_containers=True)
def run_on_t4(config: ExperimentConfig) -> ExperimentResult:
    return ExperimentRunner(config).run()


@app.function(gpu="L4", timeout=3600, volumes={VOLUME_MOUNT: volume}, single_use_containers=True)
def run_on_l4(config: ExperimentConfig) -> ExperimentResult:
    return ExperimentRunner(config).run()


@app.function(gpu="A10G", timeout=3600, volumes={VOLUME_MOUNT: volume}, single_use_containers=True)
def run_on_a10g(config: ExperimentConfig) -> ExperimentResult:
    return ExperimentRunner(config).run()


@app.function(gpu="L40S", timeout=3600, volumes={VOLUME_MOUNT: volume}, single_use_containers=True)
def run_on_l40s(config: ExperimentConfig) -> ExperimentResult:
    return ExperimentRunner(config).run()


@app.function(
    gpu="A100-80GB", timeout=3600, volumes={VOLUME_MOUNT: volume}, single_use_containers=True
)
def run_on_a100_80gb(config: ExperimentConfig) -> ExperimentResult:
    return ExperimentRunner(config).run()


@app.function(gpu="H100", timeout=3600, volumes={VOLUME_MOUNT: volume}, single_use_containers=True)
def run_on_h100(config: ExperimentConfig) -> ExperimentResult:
    return ExperimentRunner(config).run()


@app.function(gpu="H200", timeout=3600, volumes={VOLUME_MOUNT: volume}, single_use_containers=True)
def run_on_h200(config: ExperimentConfig) -> ExperimentResult:
    return ExperimentRunner(config).run()


GPU_FUNCTIONS: dict[str, modal.Function] = {
    "T4": run_on_t4,
    "L4": run_on_l4,
    "A10G": run_on_a10g,
    "L40S": run_on_l40s,
    "A100-80GB": run_on_a100_80gb,
    "H100": run_on_h100,
    "H200": run_on_h200,
}


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------

# Priority order: collect biggest GPUs first (they take longest to load)
_GPU_COLLECT_ORDER: list[str] = ["H200", "H100", "A100-80GB", "L40S", "A10G", "L4", "T4"]


@dataclass
class MatrixRunner:
    """Orchestrates the full experiment matrix from the local machine."""

    matrix: list[ExperimentConfig]

    @staticmethod
    def build_matrix() -> list[ExperimentConfig]:
        """Build the experiment matrix from the GPU → model mapping.

        Orders experiments so the slowest GPU tiers come first, allowing
        their results to be collected earlier.
        """
        return [
            ExperimentConfig(model=model, gpu=gpu)
            for gpu in _GPU_COLLECT_ORDER
            if gpu in GPU_MODEL_MATRIX
            for model in GPU_MODEL_MATRIX[gpu]
        ]

    def run_all(self) -> list[ExperimentResult]:
        """Fan out all experiments and collect results."""
        total_models = len(ALL_MODELS)
        total_gpus = len(ALL_GPUS)
        print(
            f"Running {len(self.matrix)} experiments "
            f"({total_models} models across {total_gpus} GPU tiers)"
        )
        print("=" * 72)

        handles = [(config, GPU_FUNCTIONS[config.gpu].spawn(config)) for config in self.matrix]

        results: list[ExperimentResult] = []
        for i, (config, handle) in enumerate(handles):
            tag = f"[{config.gpu}] {config.model}"
            try:
                result: ExperimentResult = handle.get()
                if result.error:
                    print(f"  FAIL  {tag}: {result.error}")
                else:
                    print(
                        f"  OK    {tag}: {result.findings_count} findings "
                        f"in {result.elapsed_s:.1f}s"
                    )
                results.append(result)
            except Exception as exc:
                print(f"  ERROR {tag}: {exc}")
                results.append(ExperimentResult(config=config, error=str(exc)))

            self.write_summary(results)
            print(f"  [{i + 1}/{len(handles)}] summary saved")

        self.print_summary(results)
        return results

    @staticmethod
    def write_summary(results: list[ExperimentResult]) -> None:
        """Serialize results to JSON and upload to the Modal volume."""
        summary = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "matrix": {
                "gpus": ALL_GPUS,
                "models": ALL_MODELS,
                "gpu_model_mapping": GPU_MODEL_MATRIX,
            },
            "results": [asdict(r) for r in results],
        }
        summary_name = f"summary_{int(time.time())}.json"
        summary_bytes = json.dumps(summary, indent=2).encode()
        with volume.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(summary_bytes), f"/{summary_name}")
        print("=" * 72)
        print(f"Summary written to volume: {summary_name}")

    @staticmethod
    def print_summary(results: list[ExperimentResult]) -> None:
        """Print aggregated summary to stdout."""
        total = len(results)
        ok = sum(1 for r in results if not r.error)
        total_findings = sum(r.findings_count for r in results)
        total_crashes = sum(r.crashes for r in results)
        total_invariant = sum(r.invariant_violations for r in results)
        total_divergences = sum(r.output_divergences for r in results)
        total_accounting = sum(r.accounting_mismatches for r in results)
        total_leaks = sum(r.memory_leaks for r in results)
        print(f"\n{ok}/{total} experiments succeeded, {total_findings} total findings")
        print(
            f"  CRASH: {total_crashes} | INVARIANT: {total_invariant} | "
            f"OUTPUT_DIVERGENCE: {total_divergences} | ACCOUNTING: {total_accounting} | "
            f"MEMORY_LEAK: {total_leaks}"
        )


@app.local_entrypoint()
def main() -> None:
    """Run all experiments in the matrix and print a summary."""
    matrix = MatrixRunner.build_matrix()
    runner = MatrixRunner(matrix=matrix)
    runner.run_all()
