# Experiments Module Rules

## Ownership

- `modal_runner.py` -- Modal-based experiment runner for cross-GPU/model fuzzing campaigns.

## Rules

- Experiments live outside `src/fracture/` -- they are runner scripts, not library code.
- GPU-specific Modal functions must each call the shared `_run_experiment` helper.
- Use `ExperimentConfig.to_json()` / `from_json()` for serialization across Modal boundaries.
- Do not import `fracture` at module top level in Modal functions -- import inside the function body so Modal can serialize the function before the image is built.
- Results are JSON. Write them to the Modal Volume at `/results/`.
