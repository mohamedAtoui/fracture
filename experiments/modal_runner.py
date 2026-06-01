"""Run Fracture fuzzing experiments on Modal across GPUs and models.

Fans out a matrix of (model, GPU) combinations as parallel Modal functions,
collects findings and campaign stats, and writes a summary to a persistent
volume.

Usage::

    modal run experiments/modal_runner.py

The experiment matrix is defined in ``EXPERIMENT_MATRIX`` at the bottom of
this file. Edit it to add models, GPUs, or change iteration counts.
"""

from __future__ import annotations

import io
import json
import time
from dataclasses import asdict, dataclass, field

import modal

# ---------------------------------------------------------------------------
# Image: vLLM pre-installed, fracture source mounted at runtime
# ---------------------------------------------------------------------------

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm>=0.18.0")
    .add_local_python_source("fracture", copy=True)
)

app = modal.App("fracture-experiments", image=image)
volume = modal.Volume.from_name("fracture-results", create_if_missing=True)

RESULTS_DIR = "/results"

# ---------------------------------------------------------------------------
# Experiment config / result types
# ---------------------------------------------------------------------------


@dataclass
class ExperimentConfig:
    """One cell in the (model x GPU) experiment matrix."""

    model: str
    gpu: str
    iterations: int = 200
    seed: int = 42
    warmup_requests: int = 50
    gpu_memory_utilization: float = 0.90
    enforce_eager: bool = True
    max_model_len: int = 2048

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(data: str) -> ExperimentConfig:
        return ExperimentConfig(**json.loads(data))


@dataclass
class ExperimentResult:
    """Output of a single experiment run."""

    config: ExperimentConfig
    iterations: int = 0
    findings_count: int = 0
    crashes: int = 0
    invariant_violations: int = 0
    output_divergences: int = 0
    elapsed_s: float = 0.0
    findings: list[dict[str, str]] = field(default_factory=list)
    error: str | None = None

    def to_json(self) -> str:
        data = {
            "config": asdict(self.config),
            "iterations": self.iterations,
            "findings_count": self.findings_count,
            "crashes": self.crashes,
            "invariant_violations": self.invariant_violations,
            "output_divergences": self.output_divergences,
            "elapsed_s": self.elapsed_s,
            "findings": self.findings,
            "error": self.error,
        }
        return json.dumps(data, indent=2)


# ---------------------------------------------------------------------------
# Core experiment logic (runs inside Modal containers)
# ---------------------------------------------------------------------------


def _run_experiment(config_json: str) -> str:
    """Execute a single fuzzing campaign and return JSON result."""
    import fracture
    from fracture.targets.vllm import VLLMTarget

    config = ExperimentConfig.from_json(config_json)
    start = time.monotonic()

    try:
        target = VLLMTarget(
            model=config.model,
            gpu_memory_utilization=config.gpu_memory_utilization,
            enforce_eager=config.enforce_eager,
            max_model_len=config.max_model_len,
            seed=config.seed,
        )

        findings = fracture.fuzz(
            target,
            iterations=config.iterations,
            seed=config.seed,
            warmup_requests=config.warmup_requests,
        )

        elapsed = time.monotonic() - start
        finding_dicts = [
            {
                "kind": f.kind.name,
                "severity": f.severity.name,
                "summary": f.summary,
                "oracle": f.oracle_name,
                "mutator": f.mutator_name,
            }
            for f in findings
        ]

        result = ExperimentResult(
            config=config,
            iterations=config.iterations,
            findings_count=len(findings),
            crashes=sum(1 for f in findings if f.kind.name == "CRASH"),
            invariant_violations=sum(1 for f in findings if f.kind.name == "INVARIANT_VIOLATION"),
            output_divergences=sum(1 for f in findings if f.kind.name == "OUTPUT_DIVERGENCE"),
            elapsed_s=elapsed,
            findings=finding_dicts,
        )
    except Exception as exc:
        elapsed = time.monotonic() - start
        result = ExperimentResult(
            config=config,
            elapsed_s=elapsed,
            error=f"{type(exc).__name__}: {exc}",
        )

    return result.to_json()


# ---------------------------------------------------------------------------
# GPU-specific Modal functions
#
# Modal requires the ``gpu`` parameter at decoration time, so we define one
# thin wrapper per GPU type. Each wrapper calls ``_run_experiment`` with the
# same logic — only the hardware allocation differs.
# ---------------------------------------------------------------------------


@app.function(gpu="T4", timeout=1800, volumes={RESULTS_DIR: volume})
def run_on_t4(config_json: str) -> str:
    return _run_experiment(config_json)


@app.function(gpu="L4", timeout=1800, volumes={RESULTS_DIR: volume})
def run_on_l4(config_json: str) -> str:
    return _run_experiment(config_json)


@app.function(gpu="A10G", timeout=1800, volumes={RESULTS_DIR: volume})
def run_on_a10g(config_json: str) -> str:
    return _run_experiment(config_json)


@app.function(gpu="L40S", timeout=1800, volumes={RESULTS_DIR: volume})
def run_on_l40s(config_json: str) -> str:
    return _run_experiment(config_json)


GPU_FUNCTIONS: dict[str, modal.Function] = {
    "T4": run_on_t4,
    "L4": run_on_l4,
    "A10G": run_on_a10g,
    "L40S": run_on_l40s,
}

# ---------------------------------------------------------------------------
# Experiment matrix
# ---------------------------------------------------------------------------

MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "meta-llama/Llama-3.2-1B-Instruct",
    "microsoft/Phi-4-mini-instruct",
]

GPUS = ["T4", "L4", "A10G", "L40S"]

EXPERIMENT_MATRIX: list[ExperimentConfig] = [
    ExperimentConfig(model=model, gpu=gpu) for model in MODELS for gpu in GPUS
]


# ---------------------------------------------------------------------------
# Local entrypoint: fan out all experiments in parallel
# ---------------------------------------------------------------------------


@app.local_entrypoint()
def main() -> None:
    """Run all experiments in the matrix and print a summary."""
    print(
        f"Running {len(EXPERIMENT_MATRIX)} experiments ({len(MODELS)} models x {len(GPUS)} GPUs)"
    )
    print("=" * 72)

    # Group configs by GPU and fan out via .map() per GPU type
    configs_by_gpu: dict[str, list[str]] = {}
    for config in EXPERIMENT_MATRIX:
        configs_by_gpu.setdefault(config.gpu, []).append(config.to_json())

    # Spawn all experiments across all GPU types
    handles: list[tuple[ExperimentConfig, modal.FunctionCall]] = []
    for gpu, config_jsons in configs_by_gpu.items():
        fn = GPU_FUNCTIONS[gpu]
        for config_json in config_jsons:
            config = ExperimentConfig.from_json(config_json)
            handle = fn.spawn(config_json)
            handles.append((config, handle))

    # Collect results
    results: list[dict[str, str | int | float | None]] = []
    for config, handle in handles:
        tag = f"[{config.gpu}] {config.model}"
        try:
            result_json = handle.get()
            result_data = json.loads(result_json)
            findings = result_data["findings_count"]
            elapsed = result_data["elapsed_s"]
            error = result_data.get("error")
            if error:
                print(f"  FAIL  {tag}: {error}")
            else:
                print(f"  OK    {tag}: {findings} findings in {elapsed:.1f}s")
            results.append(result_data)
        except Exception as exc:
            print(f"  ERROR {tag}: {exc}")
            results.append(
                {
                    "config": {"model": config.model, "gpu": config.gpu},
                    "error": str(exc),
                }
            )

    # Write summary to volume via batch_upload API (local entrypoint
    # does not have the volume mounted as a filesystem path).
    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "matrix": {"models": MODELS, "gpus": GPUS},
        "results": results,
    }
    summary_name = f"summary_{int(time.time())}.json"
    summary_bytes = json.dumps(summary, indent=2).encode()
    with volume.batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(summary_bytes), f"/{summary_name}")
    print("=" * 72)
    print(f"Summary written to volume: {summary_name}")

    # Print aggregate
    total = len(results)
    ok = sum(1 for r in results if not r.get("error"))
    total_findings = sum(r.get("findings_count", 0) for r in results)
    print(f"\n{ok}/{total} experiments succeeded, {total_findings} total findings")
