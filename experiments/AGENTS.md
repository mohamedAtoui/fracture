# Experiments Module Rules

## Ownership

- `modal_runner.py` -- Modal-based experiment runner for cross-GPU/model fuzzing campaigns.

## Rules

- Experiments live outside `src/fracture/` -- they are runner scripts, not library code.
- GPU-specific Modal functions must each delegate to `ExperimentRunner.run()`.
- Modal cloudpickles typed dataclasses natively -- no JSON serialization needed across the boundary. `ExperimentConfig` and `ExperimentResult` transfer directly.
- Import `fracture` inside `ExperimentRunner.run()`, not at module top level. Modal must serialize the function before the image with `fracture` installed is available.
- Results are persisted to the Modal Volume at `/results/` via `ExperimentResult.persist()`.
- Use `FuzzLoop` directly (not `fracture.Campaign`) so `loop.stats` provides finding counts without manual re-counting.
