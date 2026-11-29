# Evidence and compatibility

## Verified locally

The CPU test suite checks the abstract state model, mutators, oracles, and loop.
`uv run python examples/replay_invariant.py` replays a deliberately injected
free/allocated overlap. Its output is an oracle regression fixture; no inference
engine is involved.

## Historical campaign artifact

`results/summary.json` contains 27 recorded configurations, dated
`2026-06-02T20:02:04Z`. SHA-256:

```
ce44028e80f72865ec7645e71ac182c408fcac16986947d7eba1d22835e575aa
```

The file records configurations and finding summaries. It does not record exact
engine revisions, model revisions, mutated snapshots, or a replayable workload.
It cannot establish an independently reproduced engine defect. The external
issue mappings in `results/external_attack_vectors.md` are hypotheses and related
work, not proof that a local observation reproduces an upstream issue.

## Compatibility

| Component | Declared dependency | Verification |
|---|---|---|
| Core | Python 3.11+; standard library | CPU suite and synthetic replay |
| vLLM adapter | `vllm==0.21.0` | Private APIs inspected; no live verification in this cleanup |
| SGLang adapter | `sglang>=0.5.0` | Implemented; no verified version range |
| Historical GPU campaigns | Engine revision not saved | Not independently reproducible from summary |

A dependency declaration is not a compatibility claim. Pin a tested engine
revision and publish its replay bundle before extending the verified column.
Both adapter modules must be imported explicitly before registry lookup; importing
`fracture.targets` alone does not register engine adapters.

## Reachability labels

- `arbitrary_internal_state`: a mutation was injected; public-API reachability
  has not been demonstrated. This is the default for new findings.
- `api_reproduced`: a separate public-API workload reproduces the failure on a
  pinned engine. Set only after retaining that evidence.
- `unknown`: historical or imported observations with insufficient provenance.

Never count raw mutation failures as distinct confirmed vulnerabilities. Check
whether the adapter restored an inconsistent state, whether the state is legal,
and whether engine behaviour is expected under that unsupported corruption.
