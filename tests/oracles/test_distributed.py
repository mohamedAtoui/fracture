"""Tests for the DistributedConsistencyOracle."""

from __future__ import annotations

from fracture.oracles.distributed import DistributedConsistencyOracle
from fracture.oracles.oracle import FindingKind, StepResult
from fracture.snapshot import (
    Block,
    CacheState,
    DistributedState,
    SchedulerState,
    Snapshot,
    TransferChunk,
)


def _make_distributed_snapshot(
    *,
    rank_divergence: dict[int, set[int]] | None = None,
    transfers: list[TransferChunk] | None = None,
) -> Snapshot:
    blocks = [Block(id=i) for i in range(8)]
    dist = DistributedState(
        num_ranks=2,
        rank_cache_divergence=rank_divergence or {},
        pending_transfers=transfers or [],
    )
    return Snapshot(
        cache=CacheState(
            blocks=blocks,
            block_table={"r0": [0, 1]},
            free_block_ids={2, 3, 4, 5, 6, 7},
        ),
        scheduler=SchedulerState(waiting=[], running=["r0"], requests={}),
        distributed=dist,
    )


class TestDistributedConsistencyOracle:
    def test_no_distributed_state(self, snapshot: Snapshot) -> None:
        oracle = DistributedConsistencyOracle()
        assert oracle.check(snapshot, StepResult()) is None

    def test_clean_distributed(self) -> None:
        oracle = DistributedConsistencyOracle()
        snap = _make_distributed_snapshot()
        assert oracle.check(snap, StepResult()) is None

    def test_detects_rank_divergence(self) -> None:
        oracle = DistributedConsistencyOracle()
        snap = _make_distributed_snapshot(rank_divergence={0: {0, 1}})
        finding = oracle.check(snap, StepResult())
        assert finding is not None
        assert finding.kind == FindingKind.STATE_DESYNC
        assert "divergent" in finding.summary.lower()

    def test_detects_invalid_transfer_blocks(self) -> None:
        oracle = DistributedConsistencyOracle()
        snap = _make_distributed_snapshot(
            transfers=[
                TransferChunk(
                    request_id="r0",
                    chunk_index=0,
                    total_chunks=1,
                    block_ids=[999],
                )
            ]
        )
        finding = oracle.check(snap, StepResult())
        assert finding is not None
        assert "does not exist" in finding.summary

    def test_detects_chunk_index_exceeds_total(self) -> None:
        oracle = DistributedConsistencyOracle()
        snap = _make_distributed_snapshot(
            transfers=[
                TransferChunk(
                    request_id="r0",
                    chunk_index=5,
                    total_chunks=3,
                    block_ids=[0],
                )
            ]
        )
        finding = oracle.check(snap, StepResult())
        assert finding is not None
        assert "chunk_index" in finding.summary

    def test_detects_zero_total_chunks(self) -> None:
        oracle = DistributedConsistencyOracle()
        snap = _make_distributed_snapshot(
            transfers=[
                TransferChunk(
                    request_id="r0",
                    chunk_index=0,
                    total_chunks=0,
                    block_ids=[0],
                )
            ]
        )
        finding = oracle.check(snap, StepResult())
        assert finding is not None
        assert "total_chunks" in finding.summary
