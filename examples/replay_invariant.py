"""CPU oracle demonstration: an injected free/allocated overlap, not an engine bug."""

import copy
import json

from fracture.oracles.invariant import InvariantOracle
from fracture.oracles.oracle import StepResult
from fracture.snapshot import Block, CacheState, RequestState, SchedulerState, Snapshot


class InvariantReplay:
    @staticmethod
    def run() -> dict[str, str]:
        clean = Snapshot(
            cache=CacheState(
                blocks=[Block(id=0, ref_count=1), Block(id=1)],
                block_table={"r0": [0]},
                free_block_ids={1},
            ),
            scheduler=SchedulerState(
                waiting=[],
                running=["r0"],
                requests={"r0": RequestState(request_id="r0", status="running")},
            ),
        )
        oracle = InvariantOracle()
        assert oracle.check(clean, StepResult(snapshot_after=clean)) is None
        injected = copy.deepcopy(clean)
        injected.cache.free_block_ids.add(0)
        finding = oracle.check(clean, StepResult(snapshot_after=injected))
        assert finding is not None
        assert "both free and allocated" in finding.summary
        return {
            "engine": "synthetic fixture; no engine executed",
            "reachability": finding.reachability.value,
            "mutation": "Add allocated block 0 to the free set",
            "kind": finding.kind.name,
            "summary": finding.summary,
        }


if __name__ == "__main__":
    print(json.dumps(InvariantReplay.run(), indent=2))
