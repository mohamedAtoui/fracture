"""Core data types for Fracture.

Every type here is engine-agnostic. Target adapters translate between these
abstract types and the concrete types of a specific inference engine.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Block:
    """A single KV cache block in the abstract state model.

    Maps to a paged-attention block in vLLM or a node's page in SGLang's
    RadixCache. Frozen so it can be hashed and used in sets.
    """

    id: int
    ref_count: int = 0
    content_hash: int | None = None
    tokens: tuple[int, ...] | None = None


@dataclass
class RequestState:
    """Per-request metadata tracked by the scheduler."""

    request_id: str
    prompt_len: int = 0
    generated_len: int = 0
    status: str = "waiting"
    adapter: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CacheState:
    """Abstract representation of KV cache state.

    Captures what every inference engine has: blocks, a mapping from requests
    to their allocated blocks, a set of free blocks, and a prefix cache.
    """

    blocks: list[Block]
    block_table: dict[str, list[int]]
    free_block_ids: set[int]
    prefix_cache: dict[int, int] = field(default_factory=dict)

    @property
    def allocated_block_ids(self) -> set[int]:
        ids: set[int] = set()
        for block_ids in self.block_table.values():
            ids.update(block_ids)
        return ids

    @property
    def total_blocks(self) -> int:
        return len(self.blocks)


@dataclass
class SchedulerState:
    """Abstract representation of scheduler state."""

    waiting: list[str]
    running: list[str]
    requests: dict[str, RequestState]


@dataclass
class Snapshot:
    """A complete snapshot of an inference engine's internal state.

    This is the fundamental unit that Fracture captures, mutates, restores,
    and compares. The ``engine_specific`` dict is an escape hatch for state
    that doesn't fit the abstract model (e.g. SGLang's radix tree structure).
    """

    cache: CacheState
    scheduler: SchedulerState
    engine_specific: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def validate(self) -> list[str]:
        """Return a list of structural issues with this snapshot.

        An empty list means the snapshot is internally consistent.
        """
        issues: list[str] = []
        block_ids = {b.id for b in self.cache.blocks}

        for req_id, block_list in self.cache.block_table.items():
            for bid in block_list:
                if bid not in block_ids:
                    issues.append(
                        f"Block {bid} in request '{req_id}' block table "
                        f"is not present in cache_state.blocks"
                    )

        for bid in self.cache.free_block_ids:
            if bid not in block_ids:
                issues.append(f"Free block {bid} is not present in cache_state.blocks")

        overlap = self.cache.free_block_ids & self.cache.allocated_block_ids
        if overlap:
            issues.append(
                f"Blocks {overlap} appear in both free_block_ids and allocated block tables"
            )

        for content_hash, bid in self.cache.prefix_cache.items():
            if bid not in block_ids:
                issues.append(
                    f"Prefix cache entry hash={content_hash} points to "
                    f"block {bid} which is not in cache_state.blocks"
                )

        all_req_ids = set(self.scheduler.waiting) | set(self.scheduler.running)
        for req_id in all_req_ids:
            if req_id not in self.scheduler.requests:
                issues.append(
                    f"Request '{req_id}' is in scheduler queues but has no RequestState entry"
                )

        return issues


class Severity(Enum):
    LOW = auto()
    MEDIUM = auto()
    HIGH = auto()
    CRITICAL = auto()


class FindingKind(Enum):
    CRASH = auto()
    INVARIANT_VIOLATION = auto()
    OUTPUT_DIVERGENCE = auto()
    HANG = auto()


@dataclass
class Violation:
    """A single invariant violation detected by an oracle."""

    invariant: str
    detail: str
    severity: Severity = Severity.MEDIUM


@dataclass
class StepResult:
    """The result of executing a single engine step after restoring a snapshot."""

    crashed: bool = False
    exception: BaseException | None = None
    output_tokens: list[list[int]] | None = None
    violations: list[Violation] = field(default_factory=list)
    duration_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def invariant_violated(self) -> bool:
        return len(self.violations) > 0


@dataclass
class Finding:
    """A confirmed bug finding from a fuzzing campaign.

    Contains everything needed to understand, reproduce, and report the bug.
    """

    id: str
    kind: FindingKind
    severity: Severity
    summary: str
    mutator_name: str
    oracle_name: str
    snapshot_before: Snapshot | None = None
    step_result: StepResult | None = None
    mutation_details: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def __str__(self) -> str:
        severity_str = self.severity.name
        kind_str = self.kind.name.replace("_", " ")
        lines = [
            f"{kind_str} ({severity_str})",
            f"  {self.summary}",
            "",
            f"  Mutator: {self.mutator_name}",
            f"  Oracle:  {self.oracle_name}",
        ]
        if self.mutation_details:
            details = ", ".join(f"{k}={v}" for k, v in self.mutation_details.items())
            lines.append(f"  Details: {details}")
        lines.append(f"  Finding: {self.id}")
        return "\n".join(lines)

    def save(self, directory: Path) -> Path:
        """Save finding to a JSON file for later reproduction."""
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.id}.json"
        data = {
            "id": self.id,
            "kind": self.kind.name,
            "severity": self.severity.name,
            "summary": self.summary,
            "mutator_name": self.mutator_name,
            "oracle_name": self.oracle_name,
            "mutation_details": self.mutation_details,
            "timestamp": self.timestamp,
        }
        path.write_text(json.dumps(data, indent=2))
        return path
