"""Tests for the SchedulingDivergenceOracle."""

from __future__ import annotations

from fracture.oracles.oracle import FindingKind, StepResult
from fracture.oracles.scheduling import SchedulingDivergenceOracle
from fracture.snapshot import (
    Block,
    CacheState,
    SchedulerState,
    Snapshot,
)


def _make_snapshot(
    *,
    baseline_scheduled_tokens: int = 100,
    baseline_scheduled_count: int = 3,
) -> Snapshot:
    return Snapshot(
        cache=CacheState(
            blocks=[Block(id=i) for i in range(4)],
            block_table={},
            free_block_ids={0, 1, 2, 3},
        ),
        scheduler=SchedulerState(waiting=[], running=[], requests={}),
        engine_specific={
            "baseline_scheduled_tokens": baseline_scheduled_tokens,
            "baseline_scheduled_count": baseline_scheduled_count,
        },
    )


class TestSchedulingDivergenceOracle:
    def test_no_divergence(self) -> None:
        oracle = SchedulingDivergenceOracle()
        snap = _make_snapshot(baseline_scheduled_tokens=100, baseline_scheduled_count=3)
        result = StepResult(
            metadata={
                "scheduled_tokens": 100,
                "scheduled_count": 3,
                "preempted_count": 0,
            }
        )
        assert oracle.check(snap, result) is None

    def test_token_drop(self) -> None:
        oracle = SchedulingDivergenceOracle()
        snap = _make_snapshot(baseline_scheduled_tokens=100, baseline_scheduled_count=3)
        result = StepResult(
            metadata={
                "scheduled_tokens": 30,
                "scheduled_count": 3,
                "preempted_count": 0,
            }
        )
        finding = oracle.check(snap, result)
        assert finding is not None
        assert finding.kind == FindingKind.OUTPUT_DIVERGENCE
        assert "dropped" in finding.summary

    def test_request_count_dropped(self) -> None:
        oracle = SchedulingDivergenceOracle()
        snap = _make_snapshot(baseline_scheduled_tokens=100, baseline_scheduled_count=3)
        result = StepResult(
            metadata={
                "scheduled_tokens": 100,
                "scheduled_count": 1,
                "preempted_count": 0,
            }
        )
        finding = oracle.check(snap, result)
        assert finding is not None
        assert "request count dropped" in finding.summary

    def test_request_count_grew(self) -> None:
        oracle = SchedulingDivergenceOracle()
        snap = _make_snapshot(baseline_scheduled_tokens=100, baseline_scheduled_count=3)
        result = StepResult(
            metadata={
                "scheduled_tokens": 100,
                "scheduled_count": 5,
                "preempted_count": 0,
            }
        )
        finding = oracle.check(snap, result)
        assert finding is not None
        assert "grew" in finding.summary

    def test_preemptions_detected(self) -> None:
        oracle = SchedulingDivergenceOracle()
        snap = _make_snapshot(baseline_scheduled_tokens=100, baseline_scheduled_count=3)
        result = StepResult(
            metadata={
                "scheduled_tokens": 100,
                "scheduled_count": 3,
                "preempted_count": 2,
            }
        )
        finding = oracle.check(snap, result)
        assert finding is not None
        assert "preempted" in finding.summary

    def test_crashed_returns_none(self) -> None:
        oracle = SchedulingDivergenceOracle()
        snap = _make_snapshot()
        result = StepResult(crashed=True)
        assert oracle.check(snap, result) is None

    def test_missing_baseline_returns_none(self) -> None:
        oracle = SchedulingDivergenceOracle()
        snap = Snapshot(
            cache=CacheState(blocks=[], block_table={}, free_block_ids=set()),
            scheduler=SchedulerState(waiting=[], running=[], requests={}),
        )
        result = StepResult(
            metadata={
                "scheduled_tokens": 100,
                "scheduled_count": 3,
                "preempted_count": 0,
            }
        )
        assert oracle.check(snap, result) is None

    def test_missing_metadata_returns_none(self) -> None:
        oracle = SchedulingDivergenceOracle()
        snap = _make_snapshot()
        result = StepResult()
        assert oracle.check(snap, result) is None

    def test_multiple_divergences(self) -> None:
        oracle = SchedulingDivergenceOracle()
        snap = _make_snapshot(baseline_scheduled_tokens=100, baseline_scheduled_count=3)
        result = StepResult(
            metadata={
                "scheduled_tokens": 10,
                "scheduled_count": 1,
                "preempted_count": 3,
            }
        )
        finding = oracle.check(snap, result)
        assert finding is not None
        assert finding.severity.name == "HIGH"
