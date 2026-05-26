# fracture.mutators.distributed

Distributed and disaggregated serving domain mutation strategies.

## Files

| File | Domain Function |
|---|---|
| `transfer.py` | Cross-rank transfers, ring buffer state, shared memory races, pipeline hangs |

## Adding a Mutator

If your mutator targets multi-GPU tensor-parallel state, disaggregated prefill/decode transfers, or cross-rank coordination, add it here. See the parent `AGENTS.md` for conventions.
