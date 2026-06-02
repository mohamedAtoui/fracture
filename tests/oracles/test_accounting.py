"""Tests for the AccountingOracle."""

from __future__ import annotations

from fracture.oracles.accounting import AccountingOracle
from fracture.oracles.oracle import FindingKind, StepResult
from fracture.snapshot import (
    Block,
    CacheState,
    RequestState,
    SchedulerState,
    Snapshot,
)


def _make_running_snapshot(
    *,
    num_cached_tokens: int = 0,
    prompt_len: int = 128,
    generated_len: int = 10,
    position_id: int = 0,
    has_blocks: bool = True,
) -> Snapshot:
    blocks = [Block(id=i) for i in range(4)]
    block_table = {"r0": [0, 1]} if has_blocks else {}
    return Snapshot(
        cache=CacheState(
            blocks=blocks,
            block_table=block_table,
            free_block_ids={2, 3},
        ),
        scheduler=SchedulerState(
            waiting=[],
            running=["r0"],
            requests={
                "r0": RequestState(
                    request_id="r0",
                    prompt_len=prompt_len,
                    generated_len=generated_len,
                    status="running",
                    num_cached_tokens=num_cached_tokens,
                    position_id=position_id,
                )
            },
        ),
    )


class TestAccountingOracle:
    def test_clean_snapshot(self, snapshot: Snapshot) -> None:
        oracle = AccountingOracle()
        result = StepResult(snapshot_after=snapshot)
        assert oracle.check(snapshot, result) is None

    def test_no_snapshot_after_returns_none(self) -> None:
        oracle = AccountingOracle()
        snap = _make_running_snapshot(num_cached_tokens=200)
        assert oracle.check(snap, StepResult()) is None

    def test_cached_tokens_exceed_total(self) -> None:
        oracle = AccountingOracle()
        snap = _make_running_snapshot(num_cached_tokens=200, prompt_len=128, generated_len=10)
        finding = oracle.check(snap, StepResult(snapshot_after=snap))
        assert finding is not None
        assert finding.kind == FindingKind.ACCOUNTING_MISMATCH
        assert "cached" in finding.summary.lower()

    def test_cached_tokens_without_blocks(self) -> None:
        oracle = AccountingOracle()
        snap = _make_running_snapshot(num_cached_tokens=50, has_blocks=False)
        finding = oracle.check(snap, StepResult(snapshot_after=snap))
        assert finding is not None
        assert "no blocks" in finding.summary.lower()

    def test_position_id_exceeds_bounds(self) -> None:
        oracle = AccountingOracle()
        snap = _make_running_snapshot(position_id=500, prompt_len=128, generated_len=10)
        finding = oracle.check(snap, StepResult(snapshot_after=snap))
        assert finding is not None
        assert "position_id" in finding.summary

    def test_negative_generated_len(self) -> None:
        oracle = AccountingOracle()
        snap = _make_running_snapshot(generated_len=-5)
        finding = oracle.check(snap, StepResult(snapshot_after=snap))
        assert finding is not None
        assert "negative" in finding.summary.lower()

    def test_cached_tokens_drift(self) -> None:
        oracle = AccountingOracle()
        clean = _make_running_snapshot(num_cached_tokens=128, prompt_len=128)
        post_step = _make_running_snapshot(num_cached_tokens=64, prompt_len=128)
        finding = oracle.check(clean, StepResult(snapshot_after=post_step))
        assert finding is not None
        assert finding.kind == FindingKind.ACCOUNTING_MISMATCH
        assert "drifted" in finding.summary.lower()

    def test_preemption_count_drift(self) -> None:
        oracle = AccountingOracle()
        clean = _make_running_snapshot(num_cached_tokens=128, prompt_len=128)
        post_step = _make_running_snapshot(num_cached_tokens=128, prompt_len=128)
        post_step.scheduler.requests["r0"].num_preemptions = 5
        finding = oracle.check(clean, StepResult(snapshot_after=post_step))
        assert finding is not None
        assert "preemption" in finding.summary.lower()

    def test_no_drift_when_accounting_matches(self) -> None:
        oracle = AccountingOracle()
        clean = _make_running_snapshot(num_cached_tokens=128, prompt_len=128)
        post_step = _make_running_snapshot(num_cached_tokens=128, prompt_len=128)
        finding = oracle.check(clean, StepResult(snapshot_after=post_step))
        assert finding is None
