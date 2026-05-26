"""Tests for core types: construction, validation, serialization."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from fracture.oracles.oracle import Finding, FindingKind, Severity, StepResult, Violation
from fracture.snapshot import (
    Block,
    CacheState,
    SchedulerState,
    Snapshot,
)


class TestBlock:
    def test_frozen(self) -> None:
        b = Block(id=0, ref_count=1)
        try:
            b.id = 5  # type: ignore[misc]
            raise AssertionError("Block should be frozen")
        except AttributeError:
            pass

    def test_hashable(self) -> None:
        b1 = Block(id=0, ref_count=1)
        b2 = Block(id=0, ref_count=1)
        assert hash(b1) == hash(b2)
        assert b1 == b2

    def test_defaults(self) -> None:
        b = Block(id=42)
        assert b.ref_count == 0
        assert b.content_hash is None
        assert b.tokens is None

    def test_with_tokens(self) -> None:
        b = Block(id=1, ref_count=2, tokens=(100, 200, 300))
        assert b.tokens == (100, 200, 300)


class TestCacheState:
    def test_allocated_block_ids(self) -> None:
        cache = CacheState(
            blocks=[Block(id=i) for i in range(4)],
            block_table={"r1": [0, 1], "r2": [2]},
            free_block_ids={3},
        )
        assert cache.allocated_block_ids == {0, 1, 2}

    def test_total_blocks(self) -> None:
        cache = CacheState(
            blocks=[Block(id=i) for i in range(5)],
            block_table={},
            free_block_ids=set(range(5)),
        )
        assert cache.total_blocks == 5


class TestSnapshot:
    def test_valid_snapshot_has_no_issues(self, snapshot: Snapshot) -> None:
        issues = snapshot.validate()
        assert issues == [], f"Expected no issues, got: {issues}"

    def test_invalid_block_reference(self) -> None:
        snap = Snapshot(
            cache=CacheState(
                blocks=[Block(id=0)],
                block_table={"r1": [0, 999]},
                free_block_ids=set(),
            ),
            scheduler=SchedulerState(waiting=[], running=[], requests={}),
        )
        issues = snap.validate()
        assert any("999" in i for i in issues)

    def test_free_allocated_overlap(self) -> None:
        snap = Snapshot(
            cache=CacheState(
                blocks=[Block(id=0), Block(id=1)],
                block_table={"r1": [0]},
                free_block_ids={0, 1},
            ),
            scheduler=SchedulerState(waiting=[], running=[], requests={}),
        )
        issues = snap.validate()
        assert any("both free_block_ids and allocated" in i for i in issues)

    def test_orphaned_request(self) -> None:
        snap = Snapshot(
            cache=CacheState(blocks=[], block_table={}, free_block_ids=set()),
            scheduler=SchedulerState(
                waiting=["ghost"],
                running=[],
                requests={},
            ),
        )
        issues = snap.validate()
        assert any("ghost" in i for i in issues)

    def test_invalid_prefix_cache_entry(self) -> None:
        snap = Snapshot(
            cache=CacheState(
                blocks=[Block(id=0)],
                block_table={},
                free_block_ids={0},
                prefix_cache={12345: 999},
            ),
            scheduler=SchedulerState(waiting=[], running=[], requests={}),
        )
        issues = snap.validate()
        assert any("999" in i and "prefix" in i.lower() for i in issues)


class TestFinding:
    def test_str_format(self) -> None:
        f = Finding(
            id="abc123",
            kind=FindingKind.CRASH,
            severity=Severity.CRITICAL,
            summary="Segfault in block allocator",
            mutator_name="block_swap",
            oracle_name="crash",
        )
        text = str(f)
        assert "CRASH" in text
        assert "CRITICAL" in text
        assert "Segfault" in text
        assert "block_swap" in text

    def test_save_and_load(self) -> None:
        f = Finding(
            id="test123",
            kind=FindingKind.INVARIANT_VIOLATION,
            severity=Severity.HIGH,
            summary="Block in both free and allocated",
            mutator_name="block_corrupt",
            oracle_name="invariant",
            mutation_details={"block_id": 42},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = f.save(Path(tmpdir))
            assert path.exists()
            data = json.loads(path.read_text())
            assert data["id"] == "test123"
            assert data["kind"] == "INVARIANT_VIOLATION"
            assert data["mutation_details"]["block_id"] == 42


class TestStepResult:
    def test_invariant_violated_property(self) -> None:
        clean = StepResult()
        assert not clean.invariant_violated

        violated = StepResult(violations=[Violation(invariant="test", detail="test violation")])
        assert violated.invariant_violated

    def test_crash_result(self) -> None:
        exc = RuntimeError("boom")
        result = StepResult(crashed=True, exception=exc)
        assert result.crashed
        assert result.exception is exc
