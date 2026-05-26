"""Base target with shared utilities for all engine adapters."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from pathlib import Path

from fracture.oracles.oracle import StepResult, Violation
from fracture.snapshot import Snapshot
from fracture.targets.target import WarmupConfig


class BaseTarget(ABC):
    """Abstract base class for inference engine target adapters.

    Provides shared utilities (snapshot serialization, timing, logging)
    while requiring subclasses to implement the engine-specific logic.

    Subclasses must implement:
        - ``warmup()``
        - ``snapshot()``
        - ``restore()``
        - ``step()``
        - ``check_invariants()``
    """

    @abstractmethod
    def warmup(self, config: WarmupConfig) -> None:
        """Populate the engine with realistic state."""

    @abstractmethod
    def snapshot(self) -> Snapshot:
        """Capture current internal state as an abstract Snapshot."""

    @abstractmethod
    def restore(self, snapshot: Snapshot) -> None:
        """Restore the engine to a previously captured or mutated state."""

    @abstractmethod
    def step(self) -> StepResult:
        """Execute one scheduler step and return the result."""

    @abstractmethod
    def check_invariants(self) -> list[Violation]:
        """Check engine-specific structural invariants."""

    def timed_step(self) -> StepResult:
        """Execute a step and record its duration."""
        start = time.monotonic()
        result = self.step()
        result.duration_ms = (time.monotonic() - start) * 1000
        return result

    def save_snapshot(self, snapshot: Snapshot, path: Path) -> None:
        """Serialize a snapshot to JSON for later reproduction."""
        data = {
            "timestamp": snapshot.timestamp,
            "cache": {
                "blocks": [
                    {
                        "id": b.id,
                        "ref_count": b.ref_count,
                        "content_hash": b.content_hash,
                        "tokens": list(b.tokens) if b.tokens else None,
                    }
                    for b in snapshot.cache.blocks
                ],
                "block_table": snapshot.cache.block_table,
                "free_block_ids": sorted(snapshot.cache.free_block_ids),
                "prefix_cache": {str(k): v for k, v in snapshot.cache.prefix_cache.items()},
            },
            "scheduler": {
                "waiting": snapshot.scheduler.waiting,
                "running": snapshot.scheduler.running,
                "requests": {
                    rid: {
                        "request_id": rs.request_id,
                        "prompt_len": rs.prompt_len,
                        "generated_len": rs.generated_len,
                        "status": rs.status,
                    }
                    for rid, rs in snapshot.scheduler.requests.items()
                },
            },
            "engine_specific": {},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2))
