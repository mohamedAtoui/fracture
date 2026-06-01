# Experiments

Run Fracture fuzzing campaigns on [Modal](https://modal.com) across a matrix of GPUs and models.

## Setup

```bash
# Install experiment dependencies
uv sync --group experiments

# Authenticate with Modal (opens browser)
modal token new
```

## Running

```bash
# Run the full experiment matrix (4 models × 4 GPUs = 16 experiments)
modal run experiments/modal_runner.py
```

Results are written to a Modal Volume (`fracture-results`) and printed to stdout.

## Experiment Matrix

**Models:** Qwen2.5-0.5B, Qwen2.5-1.5B, Llama-3.2-1B, Phi-4-mini

**GPUs:** T4, L4, A10G, L40S

Edit `MODELS`, `GPUS`, and `EXPERIMENT_MATRIX` in `modal_runner.py` to customize.

## Viewing Results

```bash
# List saved results on the Modal volume
modal volume ls fracture-results

# Download a summary file
modal volume get fracture-results summary_<timestamp>.json .
```
