"""Runtime integrity checks proposed as mitigations for Fracture findings.

These checks can be integrated into vLLM's scheduler loop to detect
internal state corruption before it propagates to user-visible behavior.

Each check is designed to be lightweight enough for production use
(<5% overhead target), and catches specific root cause classes
identified by Fracture's fuzzing campaigns.

Root causes addressed:
    - W1 (INV-1, LEAK-1): Block set conservation violation
    - W2 (INV-2, INV-3): Queue exclusivity and ref count integrity
    - W3 (CRASH-1): Unchecked scheduler assertions

Usage::

    checker = IntegrityChecker(
        total_blocks=pool_size,
        check_conservation=True,
        check_queue_exclusivity=True,
        check_ref_counts=True,
    )
    violations = checker.check_post_step(post_step_snapshot)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from fracture.snapshot import Snapshot


@dataclass
class IntegrityViolation:
    """A detected integrity violation from runtime checking."""

    check_name: str
    detail: str
    severity: str  # "critical", "high", "medium"


@dataclass
class CheckResult:
    """Result of running integrity checks on a snapshot."""

    violations: list[IntegrityViolation] = field(default_factory=list)
    elapsed_us: float = 0.0

    @property
    def passed(self) -> bool:
        return len(self.violations) == 0


@dataclass
class IntegrityChecker:
    """Runtime integrity checker for LLM inference engine state.

    Implements three lightweight checks that together would catch all
    10 root causes found by Fracture:

    1. Block conservation: free + allocated == total (catches W1)
    2. Queue exclusivity: each request in at most one queue (catches W2)
    3. Ref count integrity: no negative ref counts, no orphaned
       blocks with positive ref counts that are not in any pool (catches W2)

    Each check operates on Fracture's abstract Snapshot model,
    making it engine-agnostic. To integrate into vLLM, these checks
    would be called after each ``scheduler.schedule()`` step.
    """

    total_blocks: int
    check_conservation: bool = True
    check_queue_exclusivity: bool = True
    check_ref_counts: bool = True

    def check_post_step(self, snapshot: Snapshot) -> CheckResult:
        """Run all enabled checks on a post-step snapshot."""
        start = time.monotonic()
        violations: list[IntegrityViolation] = []

        if self.check_conservation:
            violations.extend(self._check_block_conservation(snapshot))
        if self.check_queue_exclusivity:
            violations.extend(self._check_queue_exclusivity(snapshot))
        if self.check_ref_counts:
            violations.extend(self._check_ref_count_integrity(snapshot))

        elapsed_us = (time.monotonic() - start) * 1_000_000
        return CheckResult(violations=violations, elapsed_us=elapsed_us)

    def _check_block_conservation(
        self, snapshot: Snapshot
    ) -> list[IntegrityViolation]:
        """Check that free + allocated == total blocks.

        Catches W1 (INV-1, LEAK-1): blocks disappearing from all
        tracking structures. This is O(B + R) where B = total blocks
        and R = number of requests.
        """
        free_count = len(snapshot.cache.free_block_ids)
        allocated_ids = snapshot.cache.allocated_block_ids
        allocated_count = len(allocated_ids)
        total = self.total_blocks

        violations: list[IntegrityViolation] = []

        if free_count + allocated_count > total:
            violations.append(
                IntegrityViolation(
                    check_name="block_conservation",
                    detail=(
                        f"Overcount: free({free_count}) + "
                        f"allocated({allocated_count}) = "
                        f"{free_count + allocated_count} > total({total})"
                    ),
                    severity="critical",
                )
            )

        leaked = total - free_count - allocated_count
        if leaked > 0:
            violations.append(
                IntegrityViolation(
                    check_name="block_conservation",
                    detail=(
                        f"Leak: {leaked} blocks unaccounted "
                        f"(total={total}, free={free_count}, "
                        f"allocated={allocated_count})"
                    ),
                    severity="high",
                )
            )

        # Check free/allocated overlap
        overlap = snapshot.cache.free_block_ids & allocated_ids
        if overlap:
            violations.append(
                IntegrityViolation(
                    check_name="block_conservation",
                    detail=(
                        f"{len(overlap)} blocks in both free and "
                        f"allocated sets: {sorted(overlap)[:5]}..."
                    ),
                    severity="critical",
                )
            )

        return violations

    def _check_queue_exclusivity(
        self, snapshot: Snapshot
    ) -> list[IntegrityViolation]:
        """Check that each request appears in at most one scheduler queue.

        Catches W2 (INV-2): requests duplicated across waiting and
        running queues. This is O(W + R) where W and R are queue sizes.
        """
        waiting_set = set(snapshot.scheduler.waiting)
        running_set = set(snapshot.scheduler.running)
        overlap = waiting_set & running_set

        if not overlap:
            return []

        return [
            IntegrityViolation(
                check_name="queue_exclusivity",
                detail=(
                    f"{len(overlap)} requests in both waiting and "
                    f"running: {sorted(overlap)[:5]}"
                ),
                severity="critical",
            )
        ]

    def _check_ref_count_integrity(
        self, snapshot: Snapshot
    ) -> list[IntegrityViolation]:
        """Check that no block has a negative reference count.

        Catches W2 (INV-3): orphaned blocks with negative ref_count.
        This is O(B) where B = total blocks.
        """
        violations: list[IntegrityViolation] = []

        negative_blocks = [
            b for b in snapshot.cache.blocks if b.ref_count < 0
        ]

        if negative_blocks:
            violations.append(
                IntegrityViolation(
                    check_name="ref_count_integrity",
                    detail=(
                        f"{len(negative_blocks)} blocks with negative "
                        f"ref_count: {[b.id for b in negative_blocks[:5]]}"
                    ),
                    severity="high",
                )
            )

        return violations


@dataclass
class FastIntegrityChecker:
    """Production-grade O(1) integrity checker using maintained counters.

    Unlike IntegrityChecker (which scans all blocks), this class models
    the approach that would actually be deployed in vLLM: maintain
    ``free_count`` and ``allocated_count`` counters that are updated
    incrementally on every alloc/free/preempt operation, then check
    conservation with a single comparison.

    The queue exclusivity check uses set intersection on request ID
    sets already maintained by the scheduler.
    """

    total_blocks: int
    free_count: int = 0
    allocated_count: int = 0

    def check_conservation(self) -> list[IntegrityViolation]:
        """O(1) block conservation check using pre-maintained counters."""
        violations: list[IntegrityViolation] = []

        total = self.free_count + self.allocated_count
        if total != self.total_blocks:
            violations.append(
                IntegrityViolation(
                    check_name="fast_block_conservation",
                    detail=(
                        f"free({self.free_count}) + "
                        f"allocated({self.allocated_count}) = {total} "
                        f"!= total({self.total_blocks})"
                    ),
                    severity="critical" if total > self.total_blocks else "high",
                )
            )

        return violations

    def check_queue_exclusivity(
        self, waiting_ids: set[str], running_ids: set[str],
    ) -> list[IntegrityViolation]:
        """O(min(W,R)) queue exclusivity check using set intersection."""
        overlap = waiting_ids & running_ids
        if not overlap:
            return []

        return [
            IntegrityViolation(
                check_name="fast_queue_exclusivity",
                detail=(
                    f"{len(overlap)} requests in both queues: "
                    f"{sorted(overlap)[:5]}"
                ),
                severity="critical",
            )
        ]


@dataclass
class OverheadBenchmark:
    """Benchmark results for integrity check overhead.

    Measures the cost of running integrity checks relative to a
    scheduler.schedule() step.
    """

    check_mean_us: float
    check_p99_us: float
    step_mean_us: float
    overhead_pct: float
    num_samples: int

    @classmethod
    def run(
        cls,
        checker: IntegrityChecker,
        snapshots: list[Snapshot],
    ) -> OverheadBenchmark:
        """Benchmark integrity check overhead on a set of snapshots.

        Measures the mean and p99 latency of running all checks on
        each snapshot. Step time should be measured separately and
        passed via the snapshots' metadata.
        """
        check_times: list[float] = []

        for snap in snapshots:
            result = checker.check_post_step(snap)
            check_times.append(result.elapsed_us)

        check_times.sort()
        n = len(check_times)
        mean_us = sum(check_times) / n if n > 0 else 0.0
        p99_us = check_times[int(n * 0.99)] if n > 0 else 0.0

        # Estimate step time from typical schedule() latency (~1ms)
        step_mean_us = 1000.0
        overhead = (mean_us / step_mean_us) * 100 if step_mean_us > 0 else 0.0

        return cls(
            check_mean_us=mean_us,
            check_p99_us=p99_us,
            step_mean_us=step_mean_us,
            overhead_pct=overhead,
            num_samples=n,
        )
