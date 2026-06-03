"""Tests for finding deduplication by stable signature.

Regression coverage for the bug where ``deduplicate_key`` keyed on the
human-readable ``summary`` (which embeds variable block IDs / counts), so no
two findings ever collided and counts were inflated. Findings that trip the
same invariant set with different concrete values must now deduplicate.
"""

from __future__ import annotations

from fracture.loop import FuzzConfig, FuzzLoop
from fracture.oracles.crash import CrashOracle
from fracture.oracles.invariant import InvariantOracle
from fracture.oracles.oracle import FindingId, StepResult, Violation
from fracture.snapshot import Block, CacheState, SchedulerState, Snapshot
from fracture.targets.target import WarmupConfig


def _negative_ref_snapshot(block_id: int) -> Snapshot:
    """A post-step snapshot tripping ``non_negative_ref_count`` on one block."""
    return Snapshot(
        cache=CacheState(
            blocks=[Block(id=block_id, ref_count=-1)],
            block_table={},
            free_block_ids={block_id},
        ),
        scheduler=SchedulerState(waiting=[], running=[], requests={}),
    )


def _invalid_prefix_snapshot() -> Snapshot:
    """A post-step snapshot tripping ``prefix_points_to_valid_block``."""
    return Snapshot(
        cache=CacheState(
            blocks=[Block(id=0)],
            block_table={},
            free_block_ids={0},
            prefix_cache={999: 42},
        ),
        scheduler=SchedulerState(waiting=[], running=[], requests={}),
    )


class TestDeduplicateKey:
    def test_same_invariant_different_ids_same_key(self) -> None:
        """Different block IDs, same invariant -> identical dedup key."""
        oracle = InvariantOracle()
        f1 = oracle.check(
            _negative_ref_snapshot(7), StepResult(snapshot_after=_negative_ref_snapshot(7))
        )
        f2 = oracle.check(
            _negative_ref_snapshot(123), StepResult(snapshot_after=_negative_ref_snapshot(123))
        )
        assert f1 is not None and f2 is not None
        # Summaries differ (they embed the block ID) ...
        assert f1.summary != f2.summary
        # ... but the stable signature and dedup key are identical.
        assert f1.signature == f2.signature == "non_negative_ref_count"
        assert FindingId.deduplicate_key(f1) == FindingId.deduplicate_key(f2)

    def test_different_invariant_different_key(self) -> None:
        oracle = InvariantOracle()
        neg = oracle.check(
            _negative_ref_snapshot(1), StepResult(snapshot_after=_negative_ref_snapshot(1))
        )
        pref = oracle.check(
            _invalid_prefix_snapshot(), StepResult(snapshot_after=_invalid_prefix_snapshot())
        )
        assert neg is not None and pref is not None
        assert FindingId.deduplicate_key(neg) != FindingId.deduplicate_key(pref)

    def test_crash_same_type_different_message_same_key(self) -> None:
        oracle = CrashOracle()
        snap = _negative_ref_snapshot(0)
        a = oracle.check(snap, StepResult(crashed=True, exception=ValueError("alpha")))
        b = oracle.check(snap, StepResult(crashed=True, exception=ValueError("beta gamma")))
        assert a is not None and b is not None
        assert a.summary != b.summary
        assert FindingId.deduplicate_key(a) == FindingId.deduplicate_key(b)

    def test_crash_different_type_different_key(self) -> None:
        oracle = CrashOracle()
        snap = _negative_ref_snapshot(0)
        a = oracle.check(snap, StepResult(crashed=True, exception=ValueError("x")))
        b = oracle.check(snap, StepResult(crashed=True, exception=TypeError("x")))
        assert a is not None and b is not None
        assert FindingId.deduplicate_key(a) != FindingId.deduplicate_key(b)


class _StubTarget:
    """Target whose post-step snapshot trips the same invariant every step,
    but on a different block ID each time (so summaries vary, signature does not).
    """

    def __init__(self) -> None:
        self._i = 0

    def warmup(self, config: WarmupConfig) -> None:  # pragma: no cover - trivial
        return None

    def snapshot(self) -> Snapshot:
        self._i += 1
        return _negative_ref_snapshot(self._i)

    def restore(self, snapshot: Snapshot) -> None:
        return None

    def step(self) -> StepResult:
        return StepResult(crashed=False)

    def check_invariants(self) -> list[Violation]:
        return []


class _IdentityMutator:
    name = "identity"

    def mutate(self, snapshot: Snapshot, rng: object) -> Snapshot:
        return snapshot


class TestLoopDeduplication:
    def test_repeated_same_invariant_collapses_to_one(self) -> None:
        loop = FuzzLoop(
            target=_StubTarget(),
            mutator=_IdentityMutator(),
            oracles=[InvariantOracle()],
            config=FuzzConfig(iterations=5),
        )
        findings = loop.run()
        # 5 iterations each trip non_negative_ref_count on a distinct block,
        # but dedup collapses them to a single finding.
        assert loop.stats.iterations == 5
        assert loop.stats.findings == 1
        assert len(findings) == 1
        assert findings[0].signature == "non_negative_ref_count"
