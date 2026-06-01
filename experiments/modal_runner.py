"""Run Fracture fuzzing experiments on Modal across GPUs and models.

Fans out a matrix of (model, GPU) combinations as parallel Modal functions,
collects findings and campaign stats, and writes a summary to a persistent
volume.

Usage::

    modal run experiments/modal_runner.py

Edit ``MODELS`` and ``GPUS`` below to change the experiment matrix.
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
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm>=0.18.0")
    .add_local_python_source("fracture", copy=True)
)

app = modal.App("fracture-experiments", image=image)
volume = modal.Volume.from_name("fracture-results", create_if_missing=True)

VOLUME_MOUNT = "/results"

# ---------------------------------------------------------------------------
# Config & result types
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
    def from_json(raw: str) -> ExperimentConfig:
        return ExperimentConfig(**json.loads(raw))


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
        return json.dumps(asdict(self), indent=2)


# ---------------------------------------------------------------------------
# Core experiment logic (runs inside Modal containers)
# ---------------------------------------------------------------------------


def _run_experiment(config_json: str) -> str:
    """Execute a single fuzzing campaign and return JSON result."""
    import fracture
    from fracture.oracles.oracle import FindingKind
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
            crashes=sum(1 for f in findings if f.kind is FindingKind.CRASH),
            invariant_violations=sum(
                1 for f in findings if f.kind is FindingKind.INVARIANT_VIOLATION
            ),
            output_divergences=sum(1 for f in findings if f.kind is FindingKind.OUTPUT_DIVERGENCE),
            elapsed_s=elapsed,
            findings=finding_dicts,
        )
    except Exception as exc:
        elapsed = time.monotonic() - start
        tb = traceback.format_exc()
        result = ExperimentResult(
            config=config,
            elapsed_s=elapsed,
            error=f"{type(exc).__name__}: {exc}\n{tb}",
        )

    return result.to_json()


# ---------------------------------------------------------------------------
# GPU function factory
#
# Modal requires ``gpu`` at decoration time, so we generate one function per
# GPU type from the ``GPUS`` list. This avoids copy-pasting identical
# wrappers for every GPU.
# ---------------------------------------------------------------------------

MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "meta-llama/Llama-3.2-1B-Instruct",
    "microsoft/Phi-4-mini-instruct",
]

GPUS = ["T4", "L4", "A10G", "L40S"]


def _register_gpu_function(gpu: str) -> modal.Function:
    @app.function(
        gpu=gpu,
        timeout=1800,
        volumes={VOLUME_MOUNT: volume},
        name=f"run_on_{gpu.lower()}",
    )
    def _run(config_json: str) -> str:
        return _run_experiment(config_json)

    return _run


GPU_FUNCTIONS: dict[str, modal.Function] = {gpu: _register_gpu_function(gpu) for gpu in GPUS}


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------


def _build_matrix() -> list[ExperimentConfig]:
    return [ExperimentConfig(model=model, gpu=gpu) for model in MODELS for gpu in GPUS]


def _parse_result(result_json: str) -> ExperimentResult:
    """Deserialize an ExperimentResult from its JSON representation."""
    data: dict[str, object] = json.loads(result_json)
    config_data = data.get("config")
    if not isinstance(config_data, dict):
        msg = f"Expected 'config' dict, got {type(config_data)}"
        raise ValueError(msg)
    config = ExperimentConfig(**config_data)

    findings_raw = data.get("findings", [])
    findings: list[dict[str, str]] = []
    if isinstance(findings_raw, list):
        for entry in findings_raw:
            if isinstance(entry, dict):
                findings.append({str(k): str(v) for k, v in entry.items()})

    return ExperimentResult(
        config=config,
        iterations=int(data.get("iterations", 0) or 0),
        findings_count=int(data.get("findings_count", 0) or 0),
        crashes=int(data.get("crashes", 0) or 0),
        invariant_violations=int(data.get("invariant_violations", 0) or 0),
        output_divergences=int(data.get("output_divergences", 0) or 0),
        elapsed_s=float(data.get("elapsed_s", 0.0) or 0.0),
        findings=findings,
        error=str(data["error"]) if data.get("error") else None,
    )


@app.local_entrypoint()
def main() -> None:
    """Run all experiments in the matrix and print a summary."""
    matrix = _build_matrix()
    print(f"Running {len(matrix)} experiments ({len(MODELS)} models x {len(GPUS)} GPUs)")
    print("=" * 72)

    # Fan out all experiments via .spawn()
    handles: list[tuple[ExperimentConfig, modal.FunctionCall]] = []
    for config in matrix:
        fn = GPU_FUNCTIONS[config.gpu]
        handle = fn.spawn(config.to_json())
        handles.append((config, handle))

    # Collect results
    results: list[ExperimentResult] = []
    for config, handle in handles:
        tag = f"[{config.gpu}] {config.model}"
        try:
            result_json = handle.get()
            result = _parse_result(result_json)
            if result.error:
                print(f"  FAIL  {tag}: {result.error}")
            else:
                print(
                    f"  OK    {tag}: {result.findings_count} findings in {result.elapsed_s:.1f}s"
                )
            results.append(result)
        except Exception as exc:
            print(f"  ERROR {tag}: {exc}")
            results.append(ExperimentResult(config=config, error=str(exc)))

    # Write summary to volume
    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "matrix": {"models": MODELS, "gpus": GPUS},
        "results": [json.loads(r.to_json()) for r in results],
    }
    summary_name = f"summary_{int(time.time())}.json"
    summary_bytes = json.dumps(summary, indent=2).encode()
    with volume.batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(summary_bytes), f"/{summary_name}")
    print("=" * 72)
    print(f"Summary written to volume: {summary_name}")

    # Aggregate
    total = len(results)
    ok = sum(1 for r in results if not r.error)
    total_findings = sum(r.findings_count for r in results)
    print(f"\n{ok}/{total} experiments succeeded, {total_findings} total findings")
