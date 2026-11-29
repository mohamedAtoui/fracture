# Fracture

Internal-state fuzzing for LLM inference engines. Fracture snapshots cache and
scheduler metadata, injects mutations, steps an engine, and checks invariants,
crashes, accounting, and output divergence.

## Status

The engine-independent core has CPU tests. vLLM and SGLang adapters are
experimental and depend on private engine APIs. The historical campaign summary
contains oracle observations, **not confirmed vulnerabilities**: it lacks engine
revision and replay snapshots. No API-reachable engine defect is established by
that summary. See [evidence and compatibility](docs/evidence.md).

A mutation can create a state normal requests never reach. Findings now carry
an explicit reachability label; the default is `arbitrary_internal_state`.
A violation after such a mutation is a robustness observation until reproduced
through a supported engine/request path.

## Quick start — CPU only

Python 3.11+ and [uv](https://docs.astral.sh/uv/) are required.

```bash
git clone https://github.com/mohamedAtoui/fracture.git
cd fracture
uv sync --locked --group dev
uv run pytest
uv run python examples/replay_invariant.py
```

The example starts from a valid two-block snapshot, injects a free/allocated
overlap, and verifies the oracle catches it. It is a synthetic demonstration,
not a vLLM or SGLang finding.

## Engine adapters

For a separate Linux/CUDA environment:

```bash
uv sync --locked --extra vllm
uv run python examples/vllm_campaign.py
```

This installs the repository's pinned vLLM dependency. It has not been verified
as a working engine campaign in the CPU test environment. Model downloads and
GPU resources are required. Do not install a similarly named PyPI project as a
substitute for this source checkout.

## Extend it

| Component | Contract |
|---|---|
| Target | Snapshot, restore, step, and engine invariants |
| Mutator | `mutate(snapshot, rng) -> Snapshot` |
| Oracle | `check(before, step_result) -> Finding | None` |

All engine-independent state lives in `src/fracture/snapshot.py`.
Mutators, oracles, and adapters own their implementations and types.
[Design notes](docs/design.md) explain the architecture.

## Layout

- `src/fracture/` — core loop, snapshots, mutators, oracles, and adapters.
- `examples/` — CPU replay and an explicit engine campaign.
- `tests/` — synthetic unit and integration tests.
- `experiments/` — optional cloud campaign runner.
- `results/` — historical observations; see the evidence caveats.

## Reporting a finding

Retain exact engine/model/source revisions, hardware and dependency versions,
initial and mutated snapshots, mutation/seed, workload, post-step observation,
and replay command. Establish reachability separately. The
[report template](docs/finding-template.md) lists the required evidence.

Apache-2.0. This fork retains upstream authorship and license notices.
