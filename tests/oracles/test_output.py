"""Tests for the OutputDivergenceOracle."""

from __future__ import annotations

from fracture.oracles.oracle import FindingKind, StepResult
from fracture.oracles.output import OutputDivergenceOracle
from fracture.snapshot import Snapshot


class TestOutputDivergenceOracle:
    def test_detects_divergence(self, snapshot: Snapshot) -> None:
        snapshot.engine_specific["baseline_output"] = [[1, 2, 3], [4, 5, 6]]
        oracle = OutputDivergenceOracle()
        result = StepResult(output_tokens=[[1, 2, 99], [4, 5, 6]])
        finding = oracle.check(snapshot, result)

        assert finding is not None
        assert finding.kind == FindingKind.OUTPUT_DIVERGENCE
        assert finding.mutation_details["divergent_requests"] == 1

    def test_no_divergence(self, snapshot: Snapshot) -> None:
        snapshot.engine_specific["baseline_output"] = [[1, 2, 3]]
        oracle = OutputDivergenceOracle()
        result = StepResult(output_tokens=[[1, 2, 3]])
        assert oracle.check(snapshot, result) is None

    def test_no_baseline(self, snapshot: Snapshot) -> None:
        oracle = OutputDivergenceOracle()
        result = StepResult(output_tokens=[[1, 2, 3]])
        assert oracle.check(snapshot, result) is None

    def test_no_output(self, snapshot: Snapshot) -> None:
        snapshot.engine_specific["baseline_output"] = [[1, 2, 3]]
        oracle = OutputDivergenceOracle()
        result = StepResult(output_tokens=None)
        assert oracle.check(snapshot, result) is None
