"""Re-count distinct findings in a released results file under stable dedup.

``results/summary.json`` was generated before the deduplication fix (see
``FindingId.deduplicate_key``), so its per-config ``findings_count`` values are
*finding instances* (one per fuzz-iteration trip), not distinct findings: the
old dedup key embedded variable block IDs / request IDs / counts and therefore
never collided.

This script re-derives the corrected, deduplicated counts directly from the
released data, without needing a GPU re-run. It is a faithful re-analysis, not
a re-run: it reconstructs a stable signature by normalizing each finding's
human-readable ``summary`` (stripping the variable ``{...}`` sets, ``[...]``
lists, and numbers, then sorting the violation clauses). That mirrors the
in-code signature (the sorted set of invariant names), so the distinct count it
reports is what a properly de-duplicating run would have recorded.

Usage::

    python experiments/recount_findings.py [path/to/summary.json]
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

_BRACE_SET = re.compile(r"\{[^}]*\}")
_BRACKET_LIST = re.compile(r"\[[^\]]*\]")
_NUMBER = re.compile(r"-?\d+")


def normalize_summary(summary: str) -> str:
    """Collapse a summary to its stable signature (no instance-specific values)."""
    s = _BRACE_SET.sub("{S}", summary)
    s = _BRACKET_LIST.sub("[L]", s)
    s = _NUMBER.sub("N", s)
    # The per-finding summary joins independent violation clauses with "; ";
    # order is not meaningful, so sort them for a stable signature.
    clauses = sorted(part.strip() for part in s.split(";"))
    return "; ".join(clauses)


def recount(summary_path: Path) -> int:
    data = json.loads(summary_path.read_text())
    results = data["results"]

    all_findings = [f for cfg in results for f in cfg["findings"]]
    raw_total = len(all_findings)

    global_signatures: set[tuple[str, str, str]] = set()
    raw_by_kind: Counter[str] = Counter()
    sig_by_kind: dict[str, set[tuple[str, str]]] = {}

    for f in all_findings:
        kind = f["kind"]
        mutator = f.get("mutator", "")
        norm = normalize_summary(f["summary"])
        global_signatures.add((kind, mutator, norm))
        raw_by_kind[kind] += 1
        sig_by_kind.setdefault(kind, set()).add((mutator, norm))

    print(f"Source: {summary_path}")
    print(f"Configs: {len(results)}")
    print()
    print(f"Finding instances (raw, current headline): {raw_total}")
    print(f"Distinct findings (deduplicated):          {len(global_signatures)}")
    print()
    print(f"{'Kind':24s} {'instances':>10s} {'distinct':>9s}")
    print(f"{'-' * 24} {'-' * 10} {'-' * 9}")
    for kind in sorted(raw_by_kind, key=lambda k: -raw_by_kind[k]):
        print(f"{kind:24s} {raw_by_kind[kind]:>10d} {len(sig_by_kind[kind]):>9d}")

    return len(global_signatures)


def main() -> None:
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        path = Path(__file__).resolve().parent.parent / "results" / "summary.json"
    if not path.exists():
        sys.exit(f"results file not found: {path}")
    recount(path)


if __name__ == "__main__":
    main()
