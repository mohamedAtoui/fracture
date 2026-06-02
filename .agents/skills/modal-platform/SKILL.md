---
name: modal-platform
description: Modal platform patterns for GPU workloads, container lifecycle, image building, and experiment runners.
---

# Modal Platform Patterns

## Container Lifecycle (CRITICAL)

**Modal reuses containers by default.** After a function call returns, the container stays warm and serves the next call. GPU memory from the previous call is NOT freed.

- If your function loads a model into GPU, the next call on the same container will find GPU memory already consumed → OOM.
- Fix: `single_use_containers=True` in `@app.function()` ensures each call gets a fresh container with full GPU VRAM.
- Alternative: explicitly cleanup GPU memory at end of function (`del model; torch.cuda.empty_cache(); gc.collect()`).

```python
@app.function(gpu="H100", single_use_containers=True)
def run_experiment(config):
    # Each call gets a fresh GPU — no stale memory
    ...
```

## GPU Allocation

- Each container gets a **dedicated GPU** (not shared with other containers).
- Supported types: T4, L4, A10, L40S, A100, A100-40GB, A100-80GB, H100, H200, B200.
- Multi-GPU: append `:N` (e.g., `gpu="H100:8"`).
- `gpu="H100"` may auto-upgrade to H200. Use `gpu="H100!"` to prevent this.
- `gpu="A100"` may auto-upgrade to A100-80GB.
- GPU fallbacks: `gpu=["H100", "A100-80GB"]` for availability.

## Image Building

- **`pip_install_from_pyproject("pyproject.toml")`** — install deps from project's pyproject.toml. Best for projects where the model/tool is a dependency.
- **`uv_pip_install("vllm==0.21.0")`** — direct pip install. Use when you need a specific package not in your project.
- **`from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")`** — CUDA base image. Required for vLLM/torch.
- **`add_local_python_source("module_name")`** — mounts local Python source into container (does NOT install deps).
- **`.env({"KEY": "VALUE"})`** — set environment variables in the image.

## Function Patterns

- `@app.function(gpu="H100", timeout=3600)` — basic GPU function.
- `.spawn(arg)` — async launch, returns a handle. Use `handle.get()` to collect result.
- `.remote(arg)` — synchronous call, blocks until result.
- `.map(args)` — fan out over iterable.
- `@app.local_entrypoint()` — runs locally, orchestrates remote calls.
- Modal cloudpickles function args/returns — use typed dataclasses directly, no JSON serialization needed.

## Volumes

- `modal.Volume.from_name("name", create_if_missing=True)` — persistent storage.
- Mount via `volumes={"/path": volume}` in `@app.function()`.
- Write via `volume.batch_upload(force=True)` context manager.

## Container Lifecycle Hooks (Class Pattern)

```python
@app.cls(gpu="H100")
class Model:
    @modal.enter()
    def load(self):
        self.model = load_model()  # runs once on container start

    @modal.method()
    def predict(self, x):
        return self.model(x)

    @modal.exit()
    def cleanup(self):
        ...  # runs on container shutdown
```

## Scaling

- Modal auto-scales containers based on demand.
- `@modal.concurrent(max_inputs=100)` — allow multiple concurrent inputs per container (for I/O-bound or vLLM continuous batching).
- Default: 1 input per container at a time.
- `scaledown_window=15*60` — keep container alive for 15 min after last request.

## vLLM on Modal

- Use `VLLM_ENABLE_V1_MULTIPROCESSING=0` when you need `InprocClient` (e.g., Fracture accessing engine internals).
- Default vLLM uses multiprocess mode (`SyncMPClient`) which spawns a subprocess — this is fine for serving but prevents direct state access.
- `enforce_eager=True` disables torch.compile and CUDA graphs (faster startup, less memory, but slower inference).
- VRAM rule of thumb: ~2 GB per 1B parameters at fp16.
